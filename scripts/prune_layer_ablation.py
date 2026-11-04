"""Which layers does block pruning break? Prune one decoder layer's MLP at a time.

The first pruning check on Qwen3-1.7B (2026-11-04) gave sane dense (14.6) and
unstructured-Wanda (21.0 at 50%) perplexities but block-pruned perplexities in the
hundreds of thousands, with a cliff between 10% and 20% sparsity even for random
layouts. This prunes a single layer per run so the damage can be attributed:
a few layers blowing up on their own points at massive-activation channels, a
uniform spread points at the per-matrix selection.

    uv run python scripts/prune_layer_ablation.py --criterion wanda --block 64 --sparsity 0.5
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from spartan.data.text import calibration_batches, load_text, perplexity, tokenize_to_chunks
from spartan.models.patch import (
    collect_calibration_stats,
    decoder_layers,
    load_qwen3,
    prune_hf_mlps_in_place,
    restore_mlp_weights,
    snapshot_mlp_weights,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--criterion", default="wanda")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--layout", default="shared", choices=["shared", "independent"])
    p.add_argument("--max-windows", type=int, default=8)
    p.add_argument("--nsamples", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_qwen3(args.model, device=device)
    eval_chunks = tokenize_to_chunks(load_text("wikitext2", "test"), tok, args.seq_len)
    stats = None
    if args.criterion in ("wanda", "saliency"):
        calib = tokenize_to_chunks(load_text("wikitext2", "train"), tok, args.seq_len)
        batches = calibration_batches(calib, args.nsamples, args.batch_size, args.seed)
        stats = collect_calibration_stats(model, batches, need_grads=args.criterion == "saliency")
    snapshot = snapshot_mlp_weights(model)

    def ppl():
        return perplexity(model, eval_chunks, args.batch_size, args.max_windows)

    print(json.dumps({"layer": "none", "ppl": ppl()}))
    restore_mlp_weights(model, snapshot)
    prune_hf_mlps_in_place(model, args.criterion, args.block, 0.0, shared=args.layout == "shared",
                           stats=stats, seed=args.seed)
    print(json.dumps({"layer": "all@sparsity0", "ppl": ppl()}))

    n_layers = len(decoder_layers(model))
    for i in range(n_layers):
        t0 = time.time()
        restore_mlp_weights(model, snapshot)
        prune_hf_mlps_in_place(model, args.criterion, args.block, args.sparsity,
                               shared=args.layout == "shared", stats=stats, seed=args.seed,
                               layers={i})
        print(json.dumps({"layer": i, "ppl": ppl(), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
