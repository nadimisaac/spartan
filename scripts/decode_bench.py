"""End-to-end decode throughput of Qwen3-1.7B per MLP implementation (speed only).

Patches every decoder layer's MLP with the chosen impl (random layouts, shared
gate/up, exactly as scripts/train_timing.py does it), sparsifies once, and times
greedy bf16 decoding with a KV cache: a fixed prompt of --prompt-tokens tokens
followed by --new-tokens generated tokens, at each batch size in --batch-sizes.
Decode is the regime where the MLP is weight-bandwidth bound (M = batch size), so
this is where the kernel sweep's M <= 16 cells meet the full model. Separately,
one MLP forward at the decode shape (batch, 1, hidden) is timed so the per-call
number and the end-to-end number sit in the same CSV row.

Two modes, recorded in the `mode` column:

* eager (default): HF `model.generate(use_cache=True, do_sample=False)` with its
  DynamicCache. Wall time of the whole call, prefill and HF's per-step Python
  included. The first H100 run showed this is CPU launch-bound for every impl
  (three Triton launches per MLP cost ~0.2 ms of Python against cuBLAS's 0.07, and
  28 layers of that is the whole gap), so it says little about the kernels.
* cuda_graph (--cuda-graph): prefill eagerly into an HF StaticCache sized for
  prompt + new tokens, capture ONE decode step (static input_ids (B, 1), static
  4D attention mask, the cache's own in-place position counter) in a
  torch.cuda.CUDAGraph after three eager warm-up steps on a side stream, then
  replay it new_tokens times with greedy argmax between replays. Only the decode
  loop is timed (prefill excluded), so ms_per_token is the GPU-side cost of one
  decode step with no launch overhead. The script prints whether the graph-mode
  token sequence equals eager generate's; small divergence is expected for the
  Triton paths and is reported, not asserted.

Quality is NOT measured here: the layouts are random, so the generated text of
any sparse condition is garbage. Only tokens per second, ms per token, MLP call
times and peak memory are recorded. The quality study is scripts/prune_eval.py.

CSV columns: ..., gpu, mode, mlp_ms_per_call_graph. `mlp_ms_per_call` is the eager
per-call time (Python launch overhead included); `mlp_ms_per_call_graph` replays a
captured graph of the same forward, i.e. the kernel-only number. A CSV written by
the earlier version of this script (no mode column) is upgraded in place on the
next append: old rows get mode=eager and an empty graph column.

    uv run python scripts/decode_bench.py --impl dense
    uv run python scripts/decode_bench.py --impl io_aware --kernel v2 --block-size 64 --sparsity 0.5
    uv run python scripts/decode_bench.py --impl masked --sparsity 0.5 --batch-sizes 1 4 16 --cuda-graph

The real model needs a GPU and a ~4 GB download; the measurement helpers
(`generate_tokens_per_sec`, `time_mlp_call`, `StaticDecoder` with an eager step)
run on CPU too and are covered by tests/test_decode_bench_cpu.py on a tiny Qwen3.
The graph helpers return None / an error string without CUDA instead of raising.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch

from spartan.models.patch import (
    apply_timing_condition,
    decoder_layers,
    load_qwen3,
    load_saved_layouts,
    mlp_param_audit,
    sparsify_model,
)

FIELDS = ["model", "impl", "kernel", "block_size", "sparsity", "batch_size", "prompt_tokens",
          "new_tokens", "tokens_per_sec", "ms_per_token", "mlp_ms_per_call", "peak_mem_gb", "gpu",
          "mode", "mlp_ms_per_call_graph", "structure", "trial"]
# Columns added after the first H100 run, with the value an old row is given when a CSV is upgraded.
# structure: blocks, neurons (dense MLPs of reduced width) or layouts:<heal.py --save directory>.
LEGACY_DEFAULTS = {"mode": "eager", "mlp_ms_per_call_graph": "", "structure": "blocks", "trial": 0}
GRAPH_WARMUP_STEPS = 3


def _timed(fn, device: torch.device) -> float:
    """Wall time of fn() in ms: CUDA events on CUDA, perf_counter otherwise."""
    if device.type == "cuda":
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        return start.elapsed_time(end)
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0


def _median_ms(fn, device, *, warmup: int, repeats: int) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        return statistics.median(_timed(fn, device) for _ in range(repeats))


def make_prompt(tok, batch: int, prompt_tokens: int, device, *,
                vocab_size: int | None = None) -> dict[str, torch.Tensor]:
    """A batch of identical prompts of exactly prompt_tokens tokens.

    With a tokenizer the prompt is repeated filler text; with tok=None (tiny test
    models that have no tokenizer) it is seeded random ids below vocab_size.
    Identical rows keep the batch sweep comparable; the content does not matter for
    timing because greedy decode with min_new_tokens runs a fixed number of steps.
    """
    if tok is None:
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(0, vocab_size, (prompt_tokens,), generator=g)
    else:
        text = "The quick brown fox jumps over the lazy dog. " * (prompt_tokens // 4 + 2)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if ids.numel() < prompt_tokens:
            raise ValueError(f"filler text tokenizes to {ids.numel()} < {prompt_tokens} tokens")
    ids = ids[:prompt_tokens].unsqueeze(0).repeat(batch, 1).to(device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _pad_token_id(model, tok) -> int:
    if tok is not None:
        return tok.pad_token_id or tok.eos_token_id
    return model.config.eos_token_id or 0


def _quiet_generation_config(model) -> None:
    """Silence HF's "generation flags not valid" chatter for sampling params set by the config."""
    if model.generation_config is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None


def eager_greedy_tokens(model, tok, inputs: dict[str, torch.Tensor], new_tokens: int) -> torch.Tensor:
    """The new_tokens greedy tokens HF generate produces after the prompt (DynamicCache)."""
    _quiet_generation_config(model)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                             do_sample=False, use_cache=True, pad_token_id=_pad_token_id(model, tok))
    prompt_tokens = inputs["input_ids"].shape[1]
    assert out.shape == (inputs["input_ids"].shape[0], prompt_tokens + new_tokens), out.shape
    return out[:, prompt_tokens:]


# ---------------------------------------------------------------------------------
# Mode 1: eager HF generate
# ---------------------------------------------------------------------------------


def generate_tokens_per_sec(model, tok, batch: int, prompt_tokens: int, new_tokens: int, *,
                            warmup: int = 2, repeats: int = 5) -> dict[str, float]:
    """Median generated tokens/s of `repeats` greedy KV-cache generations after `warmup` ones.

    Returns tokens_per_sec (batch * new_tokens / wall seconds of one generate call),
    ms_per_token (wall ms / new_tokens: per-sequence inter-token latency) and
    peak_mem_gb (max_memory_allocated during the timed calls; 0.0 on CPU).
    """
    device = next(model.parameters()).device
    inputs = make_prompt(tok, batch, prompt_tokens, device, vocab_size=model.config.vocab_size)
    model.eval()

    def run():
        eager_greedy_tokens(model, tok, inputs, new_tokens)

    with torch.no_grad():
        for _ in range(warmup):
            run()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ms = _median_ms(run, device, warmup=0, repeats=repeats)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    return dict(tokens_per_sec=batch * new_tokens / (ms / 1000.0), ms_per_token=ms / new_tokens,
                peak_mem_gb=peak)


# ---------------------------------------------------------------------------------
# Mode 2: static cache + one captured decode step
# ---------------------------------------------------------------------------------


class StaticDecoder:
    """Greedy decoding on an HF StaticCache through fixed-address buffers.

    `prefill(prompt_ids)` resets the cache and runs the prompt eagerly; `step_forward()`
    is one decode step reading only static tensors (input_ids (B, 1), a 4D attention
    mask (B, 1, 1, max_len) and the cache, whose position counter transformers >= 5
    keeps as a device tensor and bumps in place), so it can be captured in a
    torch.cuda.CUDAGraph and replayed. `decode(new_tokens, run_step)` drives either
    the eager step or a graph replay: unmask the next slot, run, argmax into the
    static input. The mask is built here rather than by HF because HF's builder
    decides whether to skip the mask with a host-side `.all()`, which is not allowed
    while a stream is capturing.
    """

    def __init__(self, model, batch: int, prompt_tokens: int, new_tokens: int):
        from transformers import StaticCache  # lazy: research extra

        self.model = model
        self.device = next(model.parameters()).device
        self.batch, self.prompt_tokens = batch, prompt_tokens
        self.max_len = prompt_tokens + new_tokens
        self.cache = StaticCache(config=model.config, max_cache_len=self.max_len)
        self.static_ids = torch.zeros(batch, 1, dtype=torch.long, device=self.device)
        # sdpa takes a bool mask (True = attend); eager attention adds a float mask.
        self.additive = model.config._attn_implementation == "eager"
        dtype = next(model.parameters()).dtype
        self.masked_value = torch.finfo(dtype).min if self.additive else False
        self.unmasked_value = 0.0 if self.additive else True
        self.static_mask = torch.full((batch, 1, 1, self.max_len), self.masked_value,
                                      dtype=dtype if self.additive else torch.bool, device=self.device)
        self.pos = 0

    def _causal_mask(self, q_len: int) -> torch.Tensor:
        q = torch.arange(q_len, device=self.device)[:, None]
        kv = torch.arange(self.max_len, device=self.device)[None, :]
        allowed = (kv <= q).expand(self.batch, 1, q_len, self.max_len)
        if self.additive:
            return torch.where(allowed, self.unmasked_value, self.masked_value).to(self.static_mask.dtype)
        return allowed

    def prefill(self, prompt_ids: torch.Tensor) -> None:
        assert prompt_ids.shape == (self.batch, self.prompt_tokens), prompt_ids.shape
        self.cache.reset()
        with torch.no_grad():
            logits = self.model(input_ids=prompt_ids, past_key_values=self.cache, use_cache=True,
                                attention_mask=self._causal_mask(self.prompt_tokens)).logits
        self.static_mask.fill_(self.masked_value)
        self.static_mask[..., :self.prompt_tokens] = self.unmasked_value
        self.static_ids.copy_(logits[:, -1].argmax(-1, keepdim=True))
        self.pos = self.prompt_tokens

    def step_forward(self) -> torch.Tensor:
        """One decode step on the static buffers; the body a CUDA graph captures."""
        return self.model(input_ids=self.static_ids, past_key_values=self.cache, use_cache=True,
                          attention_mask=self.static_mask).logits

    def decode(self, new_tokens: int, run_step=None) -> torch.Tensor:
        """new_tokens decode steps after prefill(); returns the (B, new_tokens) greedy tokens.

        Step i feeds generated token i (token 0 comes from the prefill logits) at
        cache slot prompt_tokens + i; its logits give token i + 1.
        """
        run_step = run_step or self.step_forward
        tokens = []
        with torch.no_grad():
            for _ in range(new_tokens):
                tokens.append(self.static_ids.clone())
                self.static_mask[..., self.pos] = self.unmasked_value
                logits = run_step()
                self.static_ids.copy_(logits[:, -1].argmax(-1, keepdim=True))
                self.pos += 1
        return torch.cat(tokens, dim=1)


def capture_graph(fn, device, *, warmup: int = GRAPH_WARMUP_STEPS):
    """Warm fn() up on a side stream (autotuning, allocations), then capture it once.

    Returns (graph, static_output); `graph.replay()` recomputes static_output in place.
    """
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        static_out = fn()
    return graph, static_out


def graph_tokens_per_sec(model, tok, batch: int, prompt_tokens: int, new_tokens: int, *,
                         warmup: int = 2, repeats: int = 5) -> dict:
    """ms per decode step from replaying one captured step new_tokens times.

    Returns tokens_per_sec, ms_per_token, peak_mem_gb, tokens (B, new_tokens) and
    tokens_match (graph tokens == eager generate tokens). Without CUDA, or when the
    capture fails (an op that is not capturable), returns the same keys with the
    numbers set to None and `error` holding the exception's first line.
    """
    device = next(model.parameters()).device
    empty = dict(tokens_per_sec=None, ms_per_token=None, peak_mem_gb=None, tokens=None,
                 tokens_match=None)
    if device.type != "cuda":
        return {**empty, "error": "cuda_graph mode needs CUDA"}
    model.eval()
    inputs = make_prompt(tok, batch, prompt_tokens, device, vocab_size=model.config.vocab_size)
    eager_tokens = eager_greedy_tokens(model, tok, inputs, new_tokens)
    try:
        dec = StaticDecoder(model, batch, prompt_tokens, new_tokens)
        dec.prefill(inputs["input_ids"])  # lazy cache allocation happens here, before capture
        graph, static_logits = capture_graph(dec.step_forward, device)

        def replay():
            graph.replay()
            return static_logits

        times_ms, tokens = [], None
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup + repeats):
            dec.prefill(inputs["input_ids"])
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            start.record()
            tokens = dec.decode(new_tokens, replay)
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(start.elapsed_time(end))
    except Exception as e:  # noqa: BLE001 - the chain of conditions must go on
        return {**empty, "error": str(e).splitlines()[0] if str(e) else type(e).__name__}
    ms = statistics.median(times_ms[warmup:])
    return dict(tokens_per_sec=batch * new_tokens / (ms / 1000.0), ms_per_token=ms / new_tokens,
                peak_mem_gb=torch.cuda.max_memory_allocated(device) / 1e9, tokens=tokens,
                tokens_match=bool(torch.equal(tokens, eager_tokens)), error="")


# ---------------------------------------------------------------------------------
# One MLP forward at the decode shape
# ---------------------------------------------------------------------------------


def _decode_input(mlp, batch: int) -> torch.Tensor:
    weight = next(mlp.parameters())
    hidden = getattr(mlp, "hidden_size", None) or mlp.gate_proj.weight.shape[1]
    return torch.randn(batch, 1, hidden, device=weight.device, dtype=weight.dtype)


def time_mlp_call(mlp, batch: int, *, warmup: int = 10, repeats: int = 50) -> float:
    """Median ms of one eager MLP forward at the decode shape (batch, 1, hidden)."""
    x = _decode_input(mlp, batch)
    return _median_ms(lambda: mlp(x), x.device, warmup=warmup, repeats=repeats)


def time_mlp_call_graph(mlp, batch: int, *, warmup: int = 10, repeats: int = 50) -> float | None:
    """Median ms of replaying a captured graph of one MLP forward; None without CUDA or if
    the capture fails."""
    x = _decode_input(mlp, batch)
    if x.device.type != "cuda":
        return None
    try:
        graph, _ = capture_graph(lambda: mlp(x), x.device)
    except Exception as e:  # noqa: BLE001
        print(f"mlp graph capture failed: {str(e).splitlines()[0] if str(e) else type(e).__name__}")
        return None
    return _median_ms(graph.replay, x.device, warmup=warmup, repeats=repeats)


# ---------------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------------


def append_row(out: Path, row: dict) -> None:
    """Append one row; a file written with an older header is rewritten with the new one
    first, old rows taking LEGACY_DEFAULTS for the columns they lack."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with out.open(newline="") as f:
            reader = csv.DictReader(f)
            old_fields, old_rows = reader.fieldnames or [], list(reader)
        if old_fields != FIELDS:
            missing = [c for c in FIELDS if c not in old_fields]
            unknown = [c for c in old_fields if c not in FIELDS]
            if unknown or any(c not in LEGACY_DEFAULTS for c in missing):
                raise ValueError(f"{out} has columns {old_fields}, cannot upgrade to {FIELDS}")
            with out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                for r in old_rows:
                    w.writerow({**LEGACY_DEFAULTS, **r})
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: ("" if v is None else v) for k, v in row.items()})


# ---------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--impl", default="dense", choices=["dense", "triton_dense", "masked", "io_aware"])
    p.add_argument("--kernel", default="v2", choices=["v2", "tillet", "cuda"])
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--independent-gate-up", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--prompt-tokens", type=int, default=64)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cuda-graph", action="store_true",
                   help="static cache + one captured decode step replayed (mode=cuda_graph)")
    p.add_argument("--out", default="results/decode_bench.csv")
    p.add_argument("--structure", default="blocks", choices=["blocks", "neurons"],
                   help="neurons: dense MLPs of reduced width on cuBLAS (needs --impl dense)")
    p.add_argument("--layouts", default="",
                   help="a heal.py --save directory: time its block layouts (--impl io_aware or masked)")
    p.add_argument("--trial", type=int, default=0, help="index of this run among repeats of its cell")
    args = p.parse_args()
    if args.structure == "neurons" and args.impl != "dense":
        p.error("--structure neurons needs --impl dense")
    if args.layouts and (args.impl not in ("io_aware", "masked") or args.structure != "blocks"):
        p.error("--layouts needs --impl io_aware or masked and no --structure")

    torch.manual_seed(args.seed)
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    model, tok = load_qwen3(args.model, device=device)
    shared = not args.independent_gate_up

    structure = f"layouts:{Path(args.layouts).name}" if args.layouts else args.structure
    layouts = None
    if args.layouts:
        layouts, _ = load_saved_layouts(args.layouts, model_name=args.model, block_size=args.block_size)
    dense_mlp_params = mlp_param_audit(model)["mlp_params"]
    pruned = args.impl != "dense" or args.structure == "neurons"
    sparsity = args.sparsity if pruned else 0.0
    if pruned:
        apply_timing_condition(model, args.impl, block_size=args.block_size, sparsity=args.sparsity,
                               seed=args.seed, shared_gate_up=shared, structure=args.structure,
                               layouts=layouts, kernel=args.kernel)
        n_sparsified = sparsify_model(model)
        audit = mlp_param_audit(model)
        audit["mlp_kept_fraction"] = audit["mlp_kept_params"] / dense_mlp_params
        if args.layouts:
            sparsity = round(1.0 - audit["mlp_kept_fraction"], 4)
        print(json.dumps({"sparsified_mlps": n_sparsified, **audit}))
    model.eval()
    # the per-call MLP timing uses the last layer: with saved layouts the first ones are dense
    mlp = decoder_layers(model)[-1].mlp
    mode = "cuda_graph" if args.cuda_graph else "eager"

    for batch in args.batch_sizes:
        if args.cuda_graph:
            gen = graph_tokens_per_sec(model, tok, batch, args.prompt_tokens, args.new_tokens,
                                       warmup=args.warmup, repeats=args.repeats)
            if gen["error"]:
                print(f"batch {batch}: cuda graph capture failed: {gen['error']}")
            else:
                print(f"batch {batch}: tokens_match={gen['tokens_match']}")
            gen = {k: gen[k] for k in ("tokens_per_sec", "ms_per_token", "peak_mem_gb")}
        else:
            gen = generate_tokens_per_sec(model, tok, batch, args.prompt_tokens, args.new_tokens,
                                          warmup=args.warmup, repeats=args.repeats)
        row = dict(model=args.model, impl=args.impl,
                   kernel=args.kernel if args.impl == "io_aware" else "",
                   block_size=args.block_size,
                   sparsity=sparsity,
                   batch_size=batch, prompt_tokens=args.prompt_tokens, new_tokens=args.new_tokens,
                   **gen, mlp_ms_per_call=time_mlp_call(mlp, batch), gpu=gpu, mode=mode,
                   mlp_ms_per_call_graph=time_mlp_call_graph(mlp, batch), structure=structure,
                   trial=args.trial)
        append_row(Path(args.out), row)
        print(json.dumps(row))


if __name__ == "__main__":
    main()
