"""End-to-end decode throughput of Qwen3-1.7B per MLP implementation (speed only).

Patches every decoder layer's MLP with the chosen impl (random layouts, shared
gate/up, exactly as scripts/train_timing.py does it), sparsifies once, and times
HF `model.generate` with a KV cache: greedy, bf16, a fixed prompt of
--prompt-tokens tokens followed by --new-tokens generated tokens, at each batch
size in --batch-sizes. Decode is the regime where the MLP is weight-bandwidth
bound (M = batch size), so this is where the kernel sweep's M <= 16 cells meet
the full model. Separately, one MLP forward at the decode shape (batch, 1, hidden)
is timed with CUDA events so the per-call number and the end-to-end number sit in
the same CSV row.

Quality is NOT measured here: the layouts are random, so the generated text of
any sparse condition is garbage. Only tokens per second, ms per token, the MLP
call time and peak memory are recorded. The quality study is scripts/prune_eval.py.

tokens_per_sec counts generated tokens only (batch_size * new_tokens) over the
wall time of the whole generate call, which includes the prefill of the prompt
and HF's per-step Python overhead. ms_per_token is its inverse per sequence, i.e.
the latency a single user sees between tokens.

    uv run python scripts/decode_bench.py --impl dense
    uv run python scripts/decode_bench.py --impl io_aware --kernel v2 --block-size 64 --sparsity 0.5
    uv run python scripts/decode_bench.py --impl masked --sparsity 0.5 --batch-sizes 1 4 16

The real model needs a GPU and a ~4 GB download; the measurement helpers
(`generate_tokens_per_sec`, `time_mlp_call`) run on CPU too and are covered by
tests/test_decode_bench_cpu.py on a tiny Qwen3.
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
    decoder_layers,
    load_qwen3,
    mlp_param_audit,
    patch_mlps,
    sparsify_model,
)

FIELDS = ["model", "impl", "kernel", "block_size", "sparsity", "batch_size", "prompt_tokens",
          "new_tokens", "tokens_per_sec", "ms_per_token", "mlp_ms_per_call", "peak_mem_gb", "gpu"]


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


def generate_tokens_per_sec(model, tok, batch: int, prompt_tokens: int, new_tokens: int, *,
                            warmup: int = 2, repeats: int = 5) -> dict[str, float]:
    """Median generated tokens/s of `repeats` greedy KV-cache generations after `warmup` ones.

    Returns tokens_per_sec (batch * new_tokens / wall seconds of one generate call),
    ms_per_token (wall ms / new_tokens: per-sequence inter-token latency) and
    peak_mem_gb (max_memory_allocated during the timed calls; 0.0 on CPU).
    """
    device = next(model.parameters()).device
    inputs = make_prompt(tok, batch, prompt_tokens, device, vocab_size=model.config.vocab_size)
    pad_id = (tok.pad_token_id or tok.eos_token_id) if tok is not None else 0
    gen_kwargs = dict(max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                      use_cache=True, pad_token_id=pad_id)
    # Silence HF's "generation flags not valid" chatter for sampling params set by the config.
    if model.generation_config is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    def run():
        out = model.generate(**inputs, **gen_kwargs)
        assert out.shape == (batch, prompt_tokens + new_tokens), out.shape

    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            run()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times_ms = [_timed(run, device) for _ in range(repeats)]
    ms = statistics.median(times_ms)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    return dict(tokens_per_sec=batch * new_tokens / (ms / 1000.0), ms_per_token=ms / new_tokens,
                peak_mem_gb=peak)


def time_mlp_call(mlp, batch: int, *, warmup: int = 10, repeats: int = 50) -> float:
    """Median ms of one MLP forward at the decode shape (batch, 1, hidden)."""
    weight = next(mlp.parameters())
    hidden = getattr(mlp, "hidden_size", None) or mlp.gate_proj.weight.shape[1]
    x = torch.randn(batch, 1, hidden, device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        for _ in range(warmup):
            mlp(x)
        times_ms = [_timed(lambda: mlp(x), weight.device) for _ in range(repeats)]
    return statistics.median(times_ms)


def append_row(out: Path, row: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--impl", default="dense", choices=["dense", "triton_dense", "masked", "io_aware"])
    p.add_argument("--kernel", default="v2", choices=["v2", "tillet"])
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--independent-gate-up", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--prompt-tokens", type=int, default=64)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="results/decode_bench.csv")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    model, tok = load_qwen3(args.model, device=device)
    shared = not args.independent_gate_up

    if args.impl != "dense":
        patch_mlps(model, args.impl, block_size=args.block_size, sparsity=args.sparsity,
                   seed=args.seed, shared_gate_up=shared, kernel=args.kernel)
        n_sparsified = sparsify_model(model)
        print(json.dumps({"sparsified_mlps": n_sparsified, **mlp_param_audit(model)}))
    model.eval()
    mlp = decoder_layers(model)[0].mlp

    for batch in args.batch_sizes:
        gen = generate_tokens_per_sec(model, tok, batch, args.prompt_tokens, args.new_tokens,
                                      warmup=args.warmup, repeats=args.repeats)
        mlp_ms = time_mlp_call(mlp, batch)
        row = dict(model=args.model, impl=args.impl,
                   kernel=args.kernel if args.impl == "io_aware" else "",
                   block_size=args.block_size,
                   sparsity=args.sparsity if args.impl != "dense" else 0.0,
                   batch_size=batch, prompt_tokens=args.prompt_tokens, new_tokens=args.new_tokens,
                   **gen, mlp_ms_per_call=mlp_ms, gpu=gpu)
        append_row(Path(args.out), row)
        print(json.dumps(row))


if __name__ == "__main__":
    main()
