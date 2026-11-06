"""Mask-then-heal on block-pruned Qwen3-1.7B (plan §6.4a, allowed by §12.2 as one
short illustration; no convergence claims).

Loads the model, scores the dense perplexity, prunes with the project's best quality
protocol (first three decoder layers dense + sequential layer-propagated least-squares
refit, `patch.prune_hf_mlps_sequential`), scores the pruned perplexity, then fine-tunes
only the MLP weights for a few hundred AdamW steps on WikiText-2 *train* windows with
the block layout held fixed, and scores again. One CSV row per run:

    uv run python scripts/heal.py --block-size 64 --sparsity 0.5 --skip-layers 3 \\
        --steps 300 --lr 2e-5 --out results/heal_h100.csv

Fixed layout: every pruned weight's block layout is read back from its zero blocks
right after pruning (`layouts_from_pruned_weights`; the sequential pruner refits in
place and does not return its layouts). During healing the gradients of dropped
blocks are masked by a tensor hook, and the dropped blocks are re-zeroed after every
optimizer step, so AdamW's decoupled weight decay cannot drift them off zero either.

Precision: the model is loaded in bf16 and the loop runs under bf16 autocast, as
`scripts/train_timing.py` does, but the trainable MLP weights are held in fp32 for
the duration of the heal. At lr 2e-5 an Adam update is ~1e-3 of a typical weight,
below bf16's half-ulp, so pure-bf16 parameters would round most updates away. The
weights go back to bf16 (and are re-masked) before the healed perplexity is scored,
so the row reports the deployable bf16 model.

Memory: 1.06B trainable MLP params in fp32 with two Adam moments plus bf16 everything
else and 4x2048 activations fits an 80 GB card. No checkpoints are written.

Calibration vs. training windows: `calibration_batches` draws `nsamples` windows
from a seeded permutation of the train split; the heal samples its batches from the
remaining windows of that same permutation, so the two sets are disjoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from spartan.data.text import calibration_batches, load_text, perplexity, tokenize_to_chunks
from spartan.layers.masks import layout_to_mask
from spartan.models.patch import decoder_layers, load_qwen3, prune_hf_mlps_sequential
from spartan.training.timing import MLPTimer

FIELDS = ["model", "criterion", "block_size", "sparsity", "skip_layers", "protocol",
          "ppl_dense", "ppl_pruned", "ppl_healed", "steps", "lr", "batch_size", "seq_len",
          "train_tokens", "n_windows", "seconds", "gpu"]


def layouts_from_pruned_weights(model, block_size: int, layers: set[int]) -> dict[str, torch.Tensor]:
    """Block layout (row_blocks, col_blocks) bool per MLP weight of the pruned layers.

    A block is "kept" iff any of its entries is nonzero. The refit never leaves a kept
    block all-zero in practice (it is a least-squares solution on real activations),
    and a dropped block is exactly zero by construction, so this is the pruner's layout.
    """
    layouts = {}
    for i, layer in enumerate(decoder_layers(model)):
        if i not in layers:
            continue
        for name, p in layer.mlp.named_parameters():
            if p.dim() != 2 or p.shape[0] % block_size or p.shape[1] % block_size:
                continue
            blocks = p.detach().view(p.shape[0] // block_size, block_size,
                                     p.shape[1] // block_size, block_size)
            layouts[f"model.layers.{i}.mlp.{name}"] = (blocks.abs().sum((1, 3)) != 0).cpu()
    return layouts


def lr_at(step: int, steps: int, lr: float, schedule: str, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    if schedule == "constant":
        return lr
    progress = (step - warmup) / max(steps - warmup, 1)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def heal(model, train_chunks: torch.Tensor, layouts_by_param: dict[str, torch.Tensor],
         steps: int, lr: float, batch_size: int, *, block_size: int = 64,
         schedule: str = "cosine", warmup: int = 10, weight_decay: float = 0.1,
         seed: int = 0, log_every: int = 20) -> float:
    """Fine-tune the MLP weights only, layout fixed; returns the final step's loss.

    `layouts_by_param` maps a parameter name (as in `model.named_parameters()`) to its
    block layout; parameters without an entry (e.g. the dense early layers) train
    unmasked. MLP weights are trained in fp32 and returned to their original dtype.
    """
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    params = dict(model.named_parameters())
    orig_dtypes = {}
    trainable = []
    for name, p in params.items():
        p.requires_grad_(".mlp." in name)
        if p.requires_grad:
            orig_dtypes[name] = p.dtype
            p.data = p.data.float()
            trainable.append(p)

    dropped = {}  # name -> bool tensor, True where the block is dropped
    hooks = []
    for name, layout in layouts_by_param.items():
        p = params[name]
        mask = layout_to_mask(layout, block_size).to(device, torch.bool)
        dropped[name] = ~mask
        hooks.append(p.register_hook(lambda g, m=mask: g * m))

    @torch.no_grad()
    def remask():
        for name, d in dropped.items():
            params[name].masked_fill_(d, 0.0)

    remask()  # the pruned weights are already zero there; this is a no-op guard
    model.train()
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay,
                            fused=cuda)
    timer = MLPTimer([layer.mlp for layer in decoder_layers(model)])
    g = torch.Generator().manual_seed(seed + 1)
    loss_val = float("nan")
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, schedule, warmup)
        idx = torch.randint(0, train_chunks.shape[0], (batch_size,), generator=g)
        batch = train_chunks[idx].to(device, non_blocking=True)
        with timer.step():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            remask()
        if step % log_every == 0 or step == steps - 1:
            loss_val = loss.item()
            print(f"step {step} loss {loss_val:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"ms/step {timer.step_ms[-1]:.1f} mlp {timer.mlp_ms[-1]:.1f}", flush=True)
    loss_val = loss.item() if steps else loss_val
    timer.close()
    for h in hooks:
        h.remove()
    del opt
    with torch.no_grad():
        for name, dtype in orig_dtypes.items():
            params[name].data = params[name].data.to(dtype)
        remask()
    for p in model.parameters():
        p.requires_grad_(True)
    model.eval()
    return loss_val


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--criterion", default="wanda", choices=["random", "magnitude", "wanda", "saliency"])
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--skip-layers", type=int, default=3,
                   help="leave the first N decoder layers dense (massive-activation layers)")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--warmup", type=int, default=10, help="linear warmup steps")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--nsamples", type=int, default=16, help="calibration windows for the refit")
    p.add_argument("--max-windows", type=int, default=32, help="evaluation windows (test split)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/heal_h100.csv")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    model, tok = load_qwen3(args.model, device=device)
    eval_chunks = tokenize_to_chunks(load_text("wikitext2", "test"), tok, args.seq_len)
    n_windows = min(args.max_windows, len(eval_chunks))
    train_all = tokenize_to_chunks(load_text("wikitext2", "train"), tok, args.seq_len)
    # Same seeded permutation as calibration_batches: the first nsamples windows calibrate
    # the refit, the rest are the healing pool.
    perm = torch.randperm(train_all.shape[0], generator=torch.Generator().manual_seed(args.seed))
    train_chunks = train_all[perm[args.nsamples:]]
    batches = list(calibration_batches(train_all, args.nsamples, args.batch_size, args.seed))
    print(f"windows: eval {n_windows}, calibration {args.nsamples}, heal pool {train_chunks.shape[0]}")

    t0 = time.time()
    ppl_dense = perplexity(model, eval_chunks, args.batch_size, args.max_windows)
    print(f"ppl dense {ppl_dense:.2f} ({time.time() - t0:.0f}s)", flush=True)

    n_layers = len(decoder_layers(model))
    if args.sparsity == 0:
        # Dense control: no pruning, the same fine-tune on the same windows. It is what a
        # pruned model's healed perplexity has to be compared with, because a few hundred
        # in-domain steps lower the dense model's WikiText-2 perplexity too.
        layouts, ppl_pruned = {}, ppl_dense
        print("sparsity 0: dense control, nothing pruned", flush=True)
    else:
        pruned_layers = set(range(args.skip_layers, n_layers))
        t0 = time.time()
        info = prune_hf_mlps_sequential(model, batches, args.criterion, args.block_size, args.sparsity,
                                        shared=True, seed=args.seed, layers=pruned_layers)
        layouts = layouts_from_pruned_weights(model, args.block_size, pruned_layers)
        print(f"pruned: kept fraction {info['kept_fraction']:.3f} over {len(pruned_layers)} layers, "
              f"{len(layouts)} masked weights ({time.time() - t0:.0f}s)", flush=True)
        ppl_pruned = perplexity(model, eval_chunks, args.batch_size, args.max_windows)
        print(f"ppl pruned {ppl_pruned:.2f}", flush=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    final_loss = heal(model, train_chunks, layouts, args.steps, args.lr, args.batch_size,
                      block_size=args.block_size, schedule=args.schedule, warmup=args.warmup,
                      weight_decay=args.weight_decay, seed=args.seed)
    seconds = round(time.time() - t0, 1)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"healed: final loss {final_loss:.4f}, {seconds}s, peak {peak:.1f} GB", flush=True)
    ppl_healed = perplexity(model, eval_chunks, args.batch_size, args.max_windows)
    print(f"ppl healed {ppl_healed:.2f}", flush=True)

    row = dict(model=args.model, criterion=args.criterion, block_size=args.block_size,
               sparsity=args.sparsity, skip_layers=args.skip_layers,
               protocol="sequential" if args.sparsity else "dense control",
               ppl_dense=ppl_dense, ppl_pruned=ppl_pruned, ppl_healed=ppl_healed,
               steps=args.steps, lr=args.lr, batch_size=args.batch_size, seq_len=args.seq_len,
               train_tokens=args.steps * args.batch_size * args.seq_len, n_windows=n_windows,
               seconds=seconds, gpu=gpu)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row))
    print(f"appended to {out}")


if __name__ == "__main__":
    main()
