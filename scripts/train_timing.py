"""Minimal training loop for timing only (plan §12, deliverable (d)). No convergence claims.

Patches Qwen3-1.7B's MLPs with the chosen impl, optionally installs criterion-derived
layouts, sparsifies once, builds AdamW, and runs a few hundred bf16-autocast steps on
real tokens. Reports ms/step, MLP ms/step (CUDA events around every MLP forward and
backward) and tokens/sec, then saves a checkpoint and reloads it into a fresh model
to prove the round trip. One CSV row per invocation.

    uv run python scripts/train_timing.py --impl dense
    uv run python scripts/train_timing.py --impl masked   --sparsity 0.5 --block-size 64
    uv run python scripts/train_timing.py --impl io_aware --sparsity 0.5 --block-size 64 --kernel v2
    uv run python scripts/train_timing.py --impl dense --structure neurons --sparsity 0.5
    uv run python scripts/train_timing.py --impl io_aware --layouts results/checkpoints/base_sp50

--structure neurons is the control that needs no sparse kernel: the dense MLPs with
(1 - sparsity) of their intermediate neurons, on cuBLAS. --layouts DIR times the block
layouts a recovery run saved (heal.py --save DIR: its dense first layers, its depth
profile), in place of a uniform random layout. --trial N numbers repeated runs of one
cell for scripts/significance.py; each trial is its own process.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from spartan.data.text import calibration_batches, load_text, tokenize_to_chunks
from spartan.models.patch import (
    apply_timing_condition,
    collect_calibration_stats,
    load_qwen3,
    load_saved_layouts,
    mlp_param_audit,
    patched_mlps,
    set_model_layouts,
    sparsify_model,
)
from spartan.training.checkpoint import load_checkpoint, save_checkpoint
from spartan.training.timing import MLPTimer

FIELDS = ["model", "impl", "kernel", "criterion", "block_size", "sparsity", "shared_gate_up", "seed",
          "batch_size", "seq_len", "steps_measured", "ms_per_step", "mlp_ms_per_step",
          "other_ms_per_step", "mlp_share", "tokens_per_sec", "mlp_kept_fraction",
          "peak_mem_gb", "final_loss", "reload_loss_match", "gpu", "structure", "trial"]


def structure_label(structure: str, layouts_dir: str) -> str:
    """The CSV's `structure` value: blocks, neurons, or layouts:<directory name>."""
    return f"layouts:{Path(layouts_dir).name}" if layouts_dir else structure


def append_row(out: Path, row: dict, fields: list[str]) -> None:
    """Append one row. A file with another header is refused, not silently misaligned."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with out.open(newline="") as f:
            header = next(csv.reader(f), None)
        if header != fields:
            raise SystemExit(f"{out} has a different header (written before the structure and "
                             f"trial columns existed?): choose a new --out")
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--impl", default="dense", choices=["dense", "triton_dense", "masked", "io_aware"])
    p.add_argument("--kernel", default="v2", choices=["v2", "tillet", "cuda"])
    p.add_argument("--criterion", default="random", choices=["random", "magnitude", "wanda", "saliency"])
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--independent-gate-up", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--data", default="wikitext2", choices=["wikitext2", "fineweb-edu"])
    p.add_argument("--out", default="results/train_timing.csv")
    p.add_argument("--ckpt-dir", default="results/checkpoints")
    p.add_argument("--structure", default="blocks", choices=["blocks", "neurons"],
                   help="neurons: dense MLPs of reduced width on cuBLAS (needs --impl dense)")
    p.add_argument("--layouts", default="",
                   help="a heal.py --save directory: time its block layouts (--impl io_aware or masked)")
    p.add_argument("--trial", type=int, default=0, help="index of this run among repeats of its cell")
    args = p.parse_args()
    if args.structure == "neurons" and args.impl != "dense":
        p.error("--structure neurons needs --impl dense")
    if args.layouts and (args.impl not in ("io_aware", "masked") or args.structure != "blocks"
                         or args.criterion != "random"):
        p.error("--layouts needs --impl io_aware or masked, and neither --structure nor --criterion")
    out = Path(args.out)
    if out.exists():  # fail on a stale header now, not after the run
        with out.open(newline="") as f:
            if next(csv.reader(f), None) != FIELDS:
                p.error(f"{out} has a different header: choose a new --out")

    torch.manual_seed(args.seed)
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    model, tok = load_qwen3(args.model, device=device)
    shared = not args.independent_gate_up
    structure = structure_label(args.structure, args.layouts)
    meta = dict(model_name=args.model, impl=args.impl, block_size=args.block_size,
                sparsity=args.sparsity, seed=args.seed, shared_gate_up=shared,
                criterion=args.criterion, structure=structure)
    layouts = None
    if args.layouts:
        layouts, _ = load_saved_layouts(args.layouts, model_name=args.model, block_size=args.block_size)
    dense_mlp_params = mlp_param_audit(model)["mlp_params"]

    chunks = tokenize_to_chunks(load_text(args.data, "train"), tok, args.seq_len)

    def build(m):
        apply_timing_condition(m, args.impl, block_size=args.block_size, sparsity=args.sparsity,
                               seed=args.seed, shared_gate_up=shared, structure=args.structure,
                               layouts=layouts, kernel=args.kernel)

    build(model)
    if args.impl != "dense" and args.criterion != "random":
        stats = None
        if args.criterion in ("wanda", "saliency"):
            batches = calibration_batches(chunks, 32, args.batch_size, args.seed)
            stats = collect_calibration_stats(model, batches, need_grads=args.criterion == "saliency")
        set_model_layouts(model, args.criterion, args.block_size, args.sparsity, shared=shared,
                          stats=stats, seed=args.seed)
    n_sparsified = sparsify_model(model)  # before the optimizer, deliberately
    audit = mlp_param_audit(model)
    # against the unpruned model's MLP parameters, so a narrowed dense MLP reads below 1
    audit["mlp_kept_fraction"] = audit["mlp_kept_params"] / dense_mlp_params
    print(json.dumps({"sparsified_mlps": n_sparsified, **audit}))

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=True)
    timer = MLPTimer(patched_mlps(model) or [layer.mlp for layer in model.model.layers])
    torch.cuda.reset_peak_memory_stats()

    g = torch.Generator().manual_seed(args.seed)
    loss_val = float("nan")
    for step in range(args.steps):
        idx = torch.randint(0, chunks.shape[0], (args.batch_size,), generator=g)
        batch = chunks[idx].to(device, non_blocking=True)
        with timer.step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 20 == 0:
            loss_val = loss.item()
            print(f"step {step} loss {loss_val:.3f} ms/step {timer.step_ms[-1]:.1f} "
                  f"mlp {timer.mlp_ms[-1]:.1f}")
    loss_val = loss.item()
    timer.close()
    summ = timer.summary(skip=args.warmup)
    tokens_per_sec = args.batch_size * args.seq_len / (summ["ms_per_step"] / 1000.0)

    # Checkpoint round trip into a fresh, unsparsified model.
    tag = (f"{args.impl}_{args.criterion}_b{args.block_size}_s{args.sparsity}_seed{args.seed}"
           f"_{structure.replace(':', '-')}")
    ckpt = save_checkpoint(Path(args.ckpt_dir) / f"{tag}.pt", model, meta, optimizer=opt, step=args.steps)
    model.eval()
    probe = chunks[:1].to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_loss = model(input_ids=probe, labels=probe).loss.item()
    del opt
    fresh, _ = load_qwen3(args.model, device=device)
    build(fresh)
    load_checkpoint(ckpt, fresh, expect_meta=meta, map_location=device)  # sparsifies from metadata
    fresh.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        new_loss = fresh(input_ids=probe, labels=probe).loss.item()
    match = abs(new_loss - ref_loss) < 1e-3
    print(f"checkpoint round trip: loss {ref_loss:.5f} -> {new_loss:.5f} match={match}")

    pruned = args.impl != "dense" or args.structure == "neurons"
    sparsity = round(1.0 - audit["mlp_kept_fraction"], 4) if args.layouts else args.sparsity
    row = dict(model=args.model, impl=args.impl, kernel=args.kernel if args.impl == "io_aware" else "",
               criterion=("saved" if args.layouts else args.criterion) if args.impl != "dense" else "",
               block_size=args.block_size,
               sparsity=sparsity if pruned else 0.0, shared_gate_up=shared,
               seed=args.seed, batch_size=args.batch_size, seq_len=args.seq_len, **summ,
               tokens_per_sec=tokens_per_sec, mlp_kept_fraction=audit["mlp_kept_fraction"],
               peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, final_loss=loss_val,
               reload_loss_match=match, gpu=gpu, structure=structure, trial=args.trial)
    append_row(out, row, FIELDS)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
