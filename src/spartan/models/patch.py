"""Patch HF Qwen3 (or any Llama-style model) with spartan's SwiGLUMLP, and one-shot
block-prune its MLPs with a chosen criterion.

Two ways to use it:

1. Quality study (scripts/prune_eval.py): keep the HF modules, compute block
   layouts per MLP from a criterion, and zero the dropped blocks *in place* in the
   HF nn.Linear weights (`prune_hf_mlps_in_place`). Perplexity depends only on
   which blocks survive, not on which kernel multiplies them, so this path has
   no custom kernels in the loop: cuBLAS speed, zero kernel risk, and a snapshot/
   restore pair lets one loaded model serve the whole sweep.

2. Timing / training (scripts/train_timing.py): replace each `layer.mlp` with a
   SwiGLUMLP of the requested impl (`patch_mlps`), optionally install
   criterion-derived layouts (`set_model_layouts`), then `sparsify_model` once
   before building the optimizer.

Both share `mlp_layouts`, so the layouts a timing run executes are exactly the
layouts the quality study scored.

Calibration statistics (`collect_calibration_stats`) are gathered once on the
unpruned model from a few hundred sequences: per layer, the L2 norm of every MLP
input feature (for Wanda, both at the MLP input and at down_proj's input) and,
if requested, the loss gradient of each MLP weight (for saliency). All layers are
scored from the same unpruned statistics (one-shot, global), a deliberate
simplification of Wanda's sequential layer-by-layer calibration.

Seeds: layer i's SwiGLUMLP gets seed + 3*i, and the MLP uses seed, seed+1 (up,
only when gate/up layouts are independent), seed+2 (down), so no two projections
in the model share a random layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from spartan.layers.masks import (
    block_magnitude,
    block_saliency,
    block_wanda,
    layout_from_scores,
    layout_to_mask,
    shared_gate_up_layout,
)
from spartan.layers.mlp import SwiGLUMLP

CRITERIA = ("random", "magnitude", "wanda", "saliency")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


# ---------------------------------------------------------------------------------
# Model access
# ---------------------------------------------------------------------------------


def decoder_layers(model) -> list[nn.Module]:
    """HF causal LMs keep decoder layers at model.model.layers (Qwen3, Llama, ...)."""
    inner = getattr(model, "model", model)
    return list(inner.layers)


def mlp_dims(model) -> tuple[int, int]:
    cfg = model.config
    return int(cfg.hidden_size), int(cfg.intermediate_size)


def load_qwen3(name: str = "Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device="cuda"):
    """Load model + tokenizer from HF. Qwen3 is ungated; weights are never redistributed."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy: research extra

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    model.eval()
    return model, tok


# ---------------------------------------------------------------------------------
# Calibration statistics
# ---------------------------------------------------------------------------------


@dataclass
class CalibStats:
    """Per decoder-layer statistics from a calibration pass over the unpruned model.

    act_norms[i] = {"mlp_in": (hidden,), "down_in": (intermediate,)}: L2 norm over
    all calibration tokens of each input feature of gate/up (mlp_in) and of down
    (down_in). grads[i] = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}:
    loss gradient summed over the calibration batches (only if collected).
    """

    act_norms: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    grads: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    n_tokens: int = 0


def collect_calibration_stats(model, batches, need_grads: bool = False) -> CalibStats:
    """Run `batches` (iterable of (B, T) token tensors) through the model with hooks.

    Activation sums of squares are accumulated in float32 on the model's device.
    With need_grads, only MLP weights require grad, the loss is the model's own
    causal-LM loss, and gradients accumulate across batches in each weight's .grad
    (cleared afterwards). Memory: Qwen3-1.7B's MLP weights are ~1.06B params, so the
    grads are ~2.1 GB in bf16.
    """
    layers = decoder_layers(model)
    sumsq: dict[int, dict[str, torch.Tensor]] = {}
    hooks = []

    def make_hook(i, key):
        def hook(module, inputs):
            x = inputs[0]
            acc = x.detach().float().reshape(-1, x.shape[-1]).square().sum(0)
            sumsq.setdefault(i, {})
            sumsq[i][key] = sumsq[i].get(key, 0) + acc
        return hook

    for i, layer in enumerate(layers):
        hooks.append(layer.mlp.register_forward_pre_hook(make_hook(i, "mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(i, "down_in")))

    requires_grad_backup = None
    if need_grads:
        requires_grad_backup = {n: p.requires_grad for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.requires_grad_(".mlp." in n)
        model.zero_grad(set_to_none=True)

    n_tokens = 0
    device = next(model.parameters()).device
    for batch in batches:
        batch = batch.to(device)
        n_tokens += batch.numel()
        if need_grads:
            out = model(input_ids=batch, labels=batch)
            out.loss.backward()
        else:
            with torch.no_grad():
                model(input_ids=batch)

    for h in hooks:
        h.remove()

    stats = CalibStats(n_tokens=n_tokens)
    for i in sumsq:
        stats.act_norms[i] = {k: v.sqrt() for k, v in sumsq[i].items()}
    if need_grads:
        for i, layer in enumerate(layers):
            stats.grads[i] = {
                name: getattr(layer.mlp, name).weight.grad.detach().clone() for name in PROJECTIONS
            }
        model.zero_grad(set_to_none=True)
        for n, p in model.named_parameters():
            p.requires_grad_(requires_grad_backup[n])
    return stats


# ---------------------------------------------------------------------------------
# Criterion -> layouts
# ---------------------------------------------------------------------------------


def block_scores(weight, criterion, block_size, *, act_norms=None, grad=None, generator=None):
    """Dispatch to layers.masks. Random scores come from `generator` for reproducibility."""
    if criterion == "random":
        rows, cols = weight.shape[0] // block_size, weight.shape[1] // block_size
        return torch.rand((rows, cols), generator=generator)
    if criterion == "magnitude":
        return block_magnitude(weight, block_size, norm="l1")
    if criterion == "wanda":
        if act_norms is None:
            raise ValueError("wanda needs activation norms (collect_calibration_stats)")
        return block_wanda(weight, act_norms, block_size)
    if criterion == "saliency":
        if grad is None:
            raise ValueError("saliency needs gradients (collect_calibration_stats(need_grads=True))")
        return block_saliency(weight, grad, block_size)
    raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")


def mlp_layouts(gate_w, up_w, down_w, criterion, block_size, sparsity, *, shared=True,
                layer_stats=None, layer_grads=None, generator=None, selection="matrix"):
    """Layouts (gate, up, down) for one MLP from its three weights and a criterion.

    shared=True derives one gate/up layout from the two projections' combined
    scores (masks.shared_gate_up_layout); down always gets its own top-k layout.
    """
    norms_in = layer_stats["mlp_in"] if layer_stats else None
    norms_down = layer_stats["down_in"] if layer_stats else None
    g = layer_grads or {}
    sg = block_scores(gate_w, criterion, block_size, act_norms=norms_in,
                      grad=g.get("gate_proj"), generator=generator)
    su = block_scores(up_w, criterion, block_size, act_norms=norms_in,
                      grad=g.get("up_proj"), generator=generator)
    sd = block_scores(down_w, criterion, block_size, act_norms=norms_down,
                      grad=g.get("down_proj"), generator=generator)
    if shared:
        gu = shared_gate_up_layout(sg.cpu(), su.cpu(), sparsity, selection)
        gate_l = up_l = gu
    else:
        gate_l = layout_from_scores(sg.cpu(), sparsity, selection)
        up_l = layout_from_scores(su.cpu(), sparsity, selection)
    return gate_l, up_l, layout_from_scores(sd.cpu(), sparsity, selection)


def _layer_generator(seed: int, layer_idx: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed + 3 * layer_idx)


# ---------------------------------------------------------------------------------
# Path 1: prune the HF modules in place (quality study)
# ---------------------------------------------------------------------------------


def snapshot_mlp_weights(model) -> dict[str, torch.Tensor]:
    """CPU copies of every MLP weight, so one loaded model can be pruned many ways."""
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if ".mlp." in n}


@torch.no_grad()
def restore_mlp_weights(model, snapshot: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    for n, w in snapshot.items():
        params[n].copy_(w.to(params[n].device))


@torch.no_grad()
def prune_hf_mlps_in_place(model, criterion, block_size, sparsity, *, shared=True,
                           stats: CalibStats | None = None, seed: int = 0,
                           layers: set[int] | None = None, selection: str = "matrix") -> dict:
    """Zero the dropped blocks of every MLP weight in place. Returns kept-parameter stats.

    `layers` restricts pruning to those decoder-layer indices (ablation studies);
    the kept fraction is then over the pruned layers only.
    """
    kept = total = 0
    for i, layer in enumerate(decoder_layers(model)):
        if layers is not None and i not in layers:
            continue
        mlp = layer.mlp
        ws = [getattr(mlp, n).weight for n in PROJECTIONS]
        layouts = mlp_layouts(
            *ws, criterion, block_size, sparsity, shared=shared,
            layer_stats=stats.act_norms.get(i) if stats else None,
            layer_grads=stats.grads.get(i) if stats else None,
            generator=_layer_generator(seed, i), selection=selection,
        )
        for w, lay in zip(ws, layouts):
            w.mul_(layout_to_mask(lay, block_size).to(w.device, w.dtype))
            kept += int(lay.sum()) * block_size * block_size
            total += w.numel()
    return {"kept_params": kept, "total_params": total, "kept_fraction": kept / total}


@torch.no_grad()
def prune_unstructured_wanda_in_place(model, sparsity, stats: CalibStats) -> dict:
    """Reference rows: element-wise Wanda, per output row (the paper's comparison group).

    For each weight row, the `sparsity` fraction of entries with the lowest
    |w_ij| * ||x_j|| is zeroed. Block structure plays no part; this is the quality
    ceiling a block criterion is measured against.
    """
    kept = total = 0
    for i, layer in enumerate(decoder_layers(model)):
        norms = stats.act_norms[i]
        for name in PROJECTIONS:
            w = getattr(layer.mlp, name).weight
            n = norms["down_in" if name == "down_proj" else "mlp_in"].to(w.device)
            metric = w.float().abs() * n[None, :]
            k = int(round(sparsity * w.shape[1]))
            if k > 0:
                drop = metric.topk(k, dim=1, largest=False).indices
                w.scatter_(1, drop, 0)
            kept += w.numel() - k * w.shape[0]
            total += w.numel()
    return {"kept_params": kept, "total_params": total, "kept_fraction": kept / total}


# ---------------------------------------------------------------------------------
# Path 2: replace MLPs with SwiGLUMLP (timing / training)
# ---------------------------------------------------------------------------------


def patch_mlps(model, impl, *, block_size=64, sparsity=0.5, seed=0, shared_gate_up=True,
               **kwargs) -> list[SwiGLUMLP]:
    """Swap every decoder layer's mlp for a SwiGLUMLP of `impl`, copying the weights."""
    hidden, inter = mlp_dims(model)
    patched = []
    for i, layer in enumerate(decoder_layers(model)):
        hf = layer.mlp
        ref = hf.gate_proj.weight
        new = SwiGLUMLP(hidden, inter, impl, block_size=block_size, sparsity=sparsity,
                        seed=seed + 3 * i, shared_gate_up=shared_gate_up,
                        device=ref.device, dtype=ref.dtype, **kwargs)
        with torch.no_grad():
            for name in PROJECTIONS:
                getattr(new, name).weight.copy_(getattr(hf, name).weight)
        layer.mlp = new
        patched.append(new)
    return patched


def patched_mlps(model) -> list[SwiGLUMLP]:
    return [layer.mlp for layer in decoder_layers(model) if isinstance(layer.mlp, SwiGLUMLP)]


def set_model_layouts(model, criterion, block_size, sparsity, *, shared=True,
                      stats: CalibStats | None = None, seed: int = 0) -> None:
    """Install criterion-derived layouts into every patched (unsparsified) MLP."""
    for i, layer in enumerate(decoder_layers(model)):
        mlp = layer.mlp
        if not isinstance(mlp, SwiGLUMLP) or not mlp.sparse_projections():
            continue
        ws = [getattr(mlp, n).weight for n in PROJECTIONS]
        gate_l, up_l, down_l = mlp_layouts(
            *ws, criterion, block_size, sparsity, shared=shared,
            layer_stats=stats.act_norms.get(i) if stats else None,
            layer_grads=stats.grads.get(i) if stats else None,
            generator=_layer_generator(seed, i),
        )
        mlp.set_layouts(gate_l, down_l, kind=criterion, up_layout=None if shared else up_l)


def sparsify_model(model) -> int:
    """Explicit one-time compression of every patched MLP. Call before building the optimizer."""
    n = 0
    for mlp in patched_mlps(model):
        mlp.sparsify()
        n += 1
    return n


def mlp_param_audit(model) -> dict:
    """Parameter counts: total, in MLPs, and effectively kept in MLPs (by layout)."""
    total = sum(p.numel() for p in model.parameters())
    mlp_total = mlp_kept = 0
    for layer in decoder_layers(model):
        for name in PROJECTIONS:
            proj = getattr(layer.mlp, name)
            if hasattr(proj, "layout"):
                n = proj.in_features * proj.out_features
                mlp_total += n
                mlp_kept += int(proj.layout.sum()) * proj.block_size ** 2
            else:
                n = proj.weight.numel()
                mlp_total += n
                mlp_kept += n
    return {"total_params": total, "mlp_params": mlp_total, "mlp_kept_params": mlp_kept,
            "mlp_share": mlp_total / total, "mlp_kept_fraction": mlp_kept / max(mlp_total, 1)}
