"""One-shot block-pruning quality study on Qwen3-1.7B (plan §12, deliverable (c)).

Sweeps criterion x block size x sparsity x gate/up layout sharing, measuring
perplexity after pruning the HF model's MLP weights in place (no custom kernels in
this loop; see models/patch.py). Also writes a dense baseline row and unstructured
Wanda reference rows. Rows are appended to the CSV as they finish, so a killed run
keeps its partial results.

    uv run python scripts/prune_eval.py --out results/prune_eval.csv
    uv run python scripts/prune_eval.py --quick    # tiny grid, few windows: pipeline check

Roughly 80 block configs + references; each perplexity pass over WikiText-2 test
at seq 2048 is ~140 windows (~20-30 s on an A100 for 1.7B), so about an hour.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import torch

from spartan.data.text import calibration_batches, load_text, perplexity, tokenize_to_chunks
from spartan.models.patch import (
    CRITERIA,
    collect_calibration_stats,
    decoder_layers,
    load_qwen3,
    prune_hf_mlps_in_place,
    prune_hf_mlps_sequential,
    prune_unstructured_wanda_in_place,
    restore_mlp_weights,
    snapshot_mlp_weights,
)

FIELDS = ["model", "criterion", "block_size", "sparsity", "layout", "selection", "reconstruct",
          "skip_layers", "ppl",
          "kept_fraction", "n_windows", "seq_len", "seconds", "gpu"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--criteria", nargs="+", default=list(CRITERIA), choices=CRITERIA)
    p.add_argument("--blocks", nargs="+", type=int, default=[16, 32, 64, 128])
    p.add_argument("--sparsities", nargs="+", type=float, default=[0.2, 0.4, 0.5, 0.6, 0.8])
    p.add_argument("--layouts", nargs="+", default=["shared", "independent"],
                   choices=["shared", "independent"])
    p.add_argument("--eval-source", default="wikitext2", choices=["wikitext2", "fineweb-edu"])
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--nsamples", type=int, default=128, help="calibration windows for wanda/saliency")
    p.add_argument("--max-windows", type=int, default=None, help="cap eval windows (speed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-unstructured", action="store_true")
    p.add_argument("--out", default="results/prune_eval.csv")
    p.add_argument("--quick", action="store_true", help="tiny grid + 8 eval windows")
    p.add_argument("--selection", nargs="+", default=["matrix"], choices=["matrix", "row"],
                   help="top-k over the whole matrix, or per block-row (Wanda's per-output group)")
    p.add_argument("--layers", default=None,
                   help="prune only these decoder layers, e.g. '6-13' or '0,2,5' (ablations); "
                        "overrides --skip-layers and is recorded in the skip_layers column")
    p.add_argument("--reconstruct", action="store_true",
                   help="least-squares refit of kept blocks on calibration Gram matrices "
                        "(block-structured SparseGPT update; see patch.reconstruct_block_rows)")
    p.add_argument("--sequential", action="store_true",
                   help="layer-propagated prune-and-refit: each layer's Gram matrices come from "
                        "the model as pruned so far (patch.prune_hf_mlps_sequential); the "
                        "reconstruct column records 'sequential'")
    p.add_argument("--skip-layers", type=int, default=0,
                   help="leave the first N decoder layers dense (massive-activation layers; "
                        "the per-layer ablation showed layers 0 and 2 alone collapse the model)")
    args = p.parse_args()
    if args.quick:
        args.criteria, args.blocks, args.sparsities = ["magnitude", "wanda"], [64], [0.5]
        args.max_windows, args.nsamples = 8, 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    model, tok = load_qwen3(args.model, device=device)
    eval_chunks = tokenize_to_chunks(load_text(args.eval_source, "test"), tok, args.seq_len)
    n_windows = len(eval_chunks) if args.max_windows is None else min(args.max_windows, len(eval_chunks))

    need_norms = any(c in ("wanda", "saliency") for c in args.criteria) or not args.no_unstructured
    need_grads = "saliency" in args.criteria
    stats = None
    batches = None
    if need_norms or args.reconstruct or args.sequential:
        calib_chunks = tokenize_to_chunks(load_text(args.eval_source, "train"), tok, args.seq_len)
        batches = list(calibration_batches(calib_chunks, args.nsamples, args.batch_size, args.seed))
        t0 = time.time()
        stats = collect_calibration_stats(model, batches, need_grads=need_grads,
                                          need_grams=args.reconstruct)
        print(f"calibration: {stats.n_tokens} tokens, grads={need_grads}, {time.time() - t0:.0f}s")

    snapshot = snapshot_mlp_weights(model)
    n_layers = len(decoder_layers(model))
    pruned_layers = set(range(args.skip_layers, n_layers))
    if args.layers:
        pruned_layers = set()
        for part in args.layers.split(","):
            lo, _, hi = part.partition("-")
            pruned_layers.update(range(int(lo), int(hi or lo) + 1))
        args.skip_layers = f"only:{args.layers}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    f = out.open("a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    def record(criterion, block, sparsity, layout, kept, t0, selection="none"):
        ppl = perplexity(model, eval_chunks, args.batch_size, args.max_windows)
        row = dict(model=args.model, criterion=criterion, block_size=block, sparsity=sparsity,
                   layout=layout, selection=selection,
                   reconstruct="sequential" if args.sequential else args.reconstruct,
                   skip_layers=args.skip_layers, ppl=ppl,
                   kept_fraction=kept,
                   n_windows=n_windows,
                   seq_len=args.seq_len, seconds=round(time.time() - t0, 1), gpu=gpu)
        writer.writerow(row)
        f.flush()
        print(json.dumps(row))

    # dense baseline
    record("dense", 0, 0.0, "none", 1.0, time.time())

    # unstructured Wanda reference rows (quality ceiling for the block criteria)
    if not args.no_unstructured and stats is not None:
        for sp in args.sparsities:
            t0 = time.time()
            restore_mlp_weights(model, snapshot)
            info = prune_unstructured_wanda_in_place(model, sp, stats)
            record("wanda_unstructured", 1, sp, "none", info["kept_fraction"], t0)

    for criterion, block, sp, layout, selection in itertools.product(
        args.criteria, args.blocks, args.sparsities, args.layouts, args.selection
    ):
        t0 = time.time()
        restore_mlp_weights(model, snapshot)
        if args.sequential:
            info = prune_hf_mlps_sequential(model, batches, criterion, block, sp,
                                            shared=(layout == "shared"), seed=args.seed,
                                            layers=pruned_layers, selection=selection,
                                            need_grads=need_grads)
        else:
            info = prune_hf_mlps_in_place(model, criterion, block, sp, shared=(layout == "shared"),
                                          stats=stats, seed=args.seed, layers=pruned_layers,
                                          selection=selection, reconstruct=args.reconstruct)
        record(criterion, block, sp, layout, info["kept_fraction"], t0, selection)

    f.close()
    print(f"appended to {out}")


if __name__ == "__main__":
    main()
