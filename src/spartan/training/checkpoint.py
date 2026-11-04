"""Metadata-validated checkpoints (the checkpoint bug, plan §4).

A checkpoint is {"meta": {...}, "model": state_dict, "optimizer": state_dict | None,
"step": int}. `meta` describes the run: model name, mlp impl, block size, sparsity,
seed, gate/up sharing, criterion. load_checkpoint compares every key of
`expect_meta` against the file and refuses on any mismatch *before* touching the
model, and the sparse layers then validate their own metadata again during
load_state_dict. "Best checkpoint" is a path chosen by the caller, never a glob.
"""

from __future__ import annotations

from pathlib import Path

import torch

META_KEYS = ("model_name", "impl", "block_size", "sparsity", "seed", "shared_gate_up", "criterion")


def save_checkpoint(path, model, meta: dict, optimizer=None, step: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "meta": dict(meta),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
    }, path)
    return path


def load_checkpoint(path, model, expect_meta: dict, optimizer=None, map_location="cpu") -> dict:
    """Validate metadata, then load weights (and optimizer state if given). Returns the record."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    meta = ckpt.get("meta")
    if meta is None:
        raise ValueError(f"{path}: no metadata; refusing to load")
    mismatches = {k: (meta.get(k), v) for k, v in expect_meta.items() if meta.get(k) != v}
    if mismatches:
        desc = ", ".join(f"{k}: checkpoint={a!r} expected={b!r}" for k, (a, b) in mismatches.items())
        raise ValueError(f"{path}: metadata mismatch ({desc})")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
