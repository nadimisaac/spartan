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
from pathlib import Path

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
    grams: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    n_tokens: int = 0


def collect_calibration_stats(model, batches, need_grads: bool = False,
                              need_grams: bool = False,
                              layers: set[int] | None = None) -> CalibStats:
    """Run `batches` (iterable of (B, T) token tensors) through the model with hooks.

    `layers` restricts the hooks (and the returned stats) to those decoder-layer
    indices; the forward pass still runs through the whole model.

    Activation sums of squares are accumulated in float32 on the model's device.
    With need_grams, the Gram matrices X^T X of the same inputs are accumulated too
    (grams[i] = {"mlp_in": (H, H), "down_in": (I, I)}, float32 on device: ~170 MB per
    layer for Qwen3-1.7B), for least-squares reconstruction after pruning.
    With need_grads, only MLP weights require grad, the loss is the model's own
    causal-LM loss, and gradients accumulate across batches in each weight's .grad
    (cleared afterwards). Memory: Qwen3-1.7B's MLP weights are ~1.06B params, so the
    grads are ~2.1 GB in bf16.
    """
    only = layers
    layers = decoder_layers(model)
    sumsq: dict[int, dict[str, torch.Tensor]] = {}
    grams: dict[int, dict[str, torch.Tensor]] = {}
    hooks = []

    def make_hook(i, key):
        def hook(module, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            sumsq.setdefault(i, {})
            sumsq[i][key] = sumsq[i].get(key, 0) + x.square().sum(0)
            if need_grams:
                grams.setdefault(i, {})
                grams[i][key] = grams[i].get(key, 0) + x.T @ x
        return hook

    for i, layer in enumerate(layers):
        if only is not None and i not in only:
            continue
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
    stats.grams = grams
    if need_grads:
        for i, layer in enumerate(layers):
            if only is not None and i not in only:
                continue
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


def sparsity_profile(sparsity: float, layers, *, depth_span: float = 0.0,
                     down_shift: float = 0.0) -> dict[int, tuple[float, float]]:
    """Per-layer (gate/up sparsity, down sparsity) with the same parameter budget as a
    uniform `sparsity` over `layers`.

    depth_span: the sparsity rises linearly with depth, from sparsity - span/2 at the
    first pruned layer to sparsity + span/2 at the last (the mean stays `sparsity`
    because every pruned layer has the same shape). down_shift: the down projection
    is pruned at sparsity - shift and gate/up at sparsity + shift/2, which keeps the
    count because gate and up together hold twice down's parameters. Negative values
    flip either direction. Every entry is checked to lie in [0, 1].
    """
    order = sorted(layers)
    profile = {}
    for k, i in enumerate(order):
        pos = (k / (len(order) - 1) - 0.5) if len(order) > 1 else 0.0
        s = sparsity + depth_span * pos
        gu, dn = s + down_shift / 2, s - down_shift
        if not (0.0 <= gu < 1.0 and 0.0 <= dn < 1.0):
            # 1.0 is excluded: it keeps no block, which deletes the MLP rather than pruning it.
            raise ValueError(f"layer {i}: gate/up sparsity {gu:.3f}, down {dn:.3f} out of [0, 1)")
        profile[i] = (gu, dn)
    return profile


def _layer_sparsity(sparsity, i: int) -> tuple[float, float]:
    """(gate/up, down) sparsity of layer i from a float or a sparsity_profile dict."""
    if isinstance(sparsity, dict):
        return sparsity[i]
    return float(sparsity), float(sparsity)


def mlp_layouts(gate_w, up_w, down_w, criterion, block_size, sparsity, *, shared=True,
                layer_stats=None, layer_grads=None, generator=None, selection="matrix",
                down_sparsity=None):
    """Layouts (gate, up, down) for one MLP from its three weights and a criterion.

    shared=True derives one gate/up layout from the two projections' combined
    scores (masks.shared_gate_up_layout); down always gets its own top-k layout,
    at `down_sparsity` when given (sparsity_profile) and at `sparsity` otherwise.

    selection="neurons" is the dropped-neuron control: whole groups of block_size
    intermediate neurons are kept or dropped (every block of their gate and up rows
    and of their down columns together), ranked by their summed block scores, at
    `sparsity`. What is left is a narrower dense MLP that needs no sparse kernel.
    """
    if down_sparsity is None:
        down_sparsity = sparsity
    norms_in = layer_stats["mlp_in"] if layer_stats else None
    norms_down = layer_stats["down_in"] if layer_stats else None
    g = layer_grads or {}
    sg = block_scores(gate_w, criterion, block_size, act_norms=norms_in,
                      grad=g.get("gate_proj"), generator=generator)
    su = block_scores(up_w, criterion, block_size, act_norms=norms_in,
                      grad=g.get("up_proj"), generator=generator)
    sd = block_scores(down_w, criterion, block_size, act_norms=norms_down,
                      grad=g.get("down_proj"), generator=generator)
    if selection == "neurons":
        def norm(x):
            x = x.detach().float().cpu()
            return x / x.mean().clamp_min(1e-30)
        group = norm(sg).sum(1) + norm(su).sum(1) + norm(sd).sum(0)
        keep = layout_from_scores(group[:, None], sparsity)[:, 0]
        gate_up = keep[:, None].expand(-1, sg.shape[1]).contiguous()
        return gate_up, gate_up, keep[None, :].expand(sd.shape[0], -1).contiguous()
    if shared:
        gu = shared_gate_up_layout(sg.cpu(), su.cpu(), sparsity, selection)
        gate_l = up_l = gu
    else:
        gate_l = layout_from_scores(sg.cpu(), sparsity, selection)
        up_l = layout_from_scores(su.cpu(), sparsity, selection)
    return gate_l, up_l, layout_from_scores(sd.cpu(), down_sparsity, selection)


def _neuron_block_profiles(gate_w, up_w, down_w, block_size, layer_stats=None):
    """Per intermediate neuron, its score mass in each hidden-side block.

    Returns (gate_up, down), both float32 (intermediate, hidden / block_size) on the CPU.
    gate_up[j, c] is neuron j's share of column-block c of gate and up (each matrix's
    scores divided by its mean first, as masks.shared_gate_up_layout does); down[j, r]
    is its share of row-block r of down. Scores are |w| times the input feature's
    activation norm when `layer_stats` is given (Wanda), |w| otherwise (magnitude).
    Summing either profile over the neurons of one block gives that block's score.
    """
    def per_neuron(w, norms, neuron_axis):
        e = w.detach().to(torch.float32).abs()
        if norms is not None:
            e = e * norms.detach().to(e.device, torch.float32)[None, :]
        e = e / e.mean().clamp_min(1e-30)
        if neuron_axis == 0:  # (intermediate, hidden): sum each run of block_size columns
            return e.view(e.shape[0], e.shape[1] // block_size, block_size).sum(-1).cpu()
        return e.view(e.shape[0] // block_size, block_size, e.shape[1]).sum(1).t().contiguous().cpu()

    norms_in = layer_stats["mlp_in"] if layer_stats else None
    norms_down = layer_stats["down_in"] if layer_stats else None
    gate_up = per_neuron(gate_w, norms_in, 0) + per_neuron(up_w, norms_in, 0)
    return gate_up, per_neuron(down_w, norms_down, 1)


def retained_score_fraction(gate_up, down, perm, block_size, sparsity, down_sparsity=None) -> float:
    """Share of the MLP's score that a top-k block layout keeps when the intermediate
    neurons are taken in the order `perm` (blocks are consecutive runs of block_size).
    Gate and up count twice, down once, as their parameter counts do."""
    if down_sparsity is None:
        down_sparsity = sparsity

    def kept(profile, s):
        blocks = profile[perm].view(-1, block_size, profile.shape[1]).sum(1)
        return float(blocks[layout_from_scores(blocks, s).bool()].sum() / blocks.sum().clamp_min(1e-30))

    return (2 * kept(gate_up, sparsity) + kept(down, down_sparsity)) / 3


def intermediate_permutation(gate_w, up_w, down_w, block_size, sparsity, *, down_sparsity=None,
                             layer_stats=None, iters: int = 6,
                             order: str = "cluster") -> tuple[torch.Tensor, dict]:
    """An order of the intermediate neurons that puts more of the score into fewer blocks.

    Why this is free: the MLP is down(silu(gate x) * up x), and intermediate neuron j is
    row j of gate and up and column j of down. Reordering the neurons (the same order
    in all three) leaves the function unchanged and costs nothing at run time; it only
    changes which neurons share a block. A block layout keeps or drops 64 neurons'
    weights to one hidden block together, so it loses least when the neurons of a
    block agree on which hidden blocks matter and on how much they matter at all.

    How: each neuron is described by its score mass per hidden block (gate/up and
    down, `_neuron_block_profiles`). Start from the neurons sorted by total mass, so
    strong neurons share blocks and weak ones do. Then a few rounds of k-means with
    equal group sizes: every group's mean profile is a centre, and neurons are placed
    nearest-centre-first in order of how much they would lose by going to their second
    choice, each group closing at block_size members. A round is kept only if it
    raises the retained score (`retained_score_fraction`), the quantity a top-k
    layout at this sparsity actually sees, so the result is never worse than the
    original order by that measure.

    What it does not promise: retained score is a proxy. A higher share kept is not a
    lower output error by itself (PermLLM, 2025, makes this point for N:M patterns),
    so the perplexity has to be measured.

    order="score" stops after the first step and returns the neurons sorted by total
    score whatever the retained score says; the dropped-neuron control uses it so that
    its groups of block_size are the strongest neurons, the next strongest, and so on.

    Returns (perm, info): perm is int64 (intermediate,), new position -> old neuron;
    info has "retained_before" and "retained_after".
    """
    gate_up, down = _neuron_block_profiles(gate_w, up_w, down_w, block_size, layer_stats)
    n = gate_up.shape[0]
    groups = n // block_size
    if n % block_size:
        raise ValueError(f"intermediate size {n} is not a multiple of block size {block_size}")

    def score(perm):
        return retained_score_fraction(gate_up, down, perm, block_size, sparsity, down_sparsity)

    identity = torch.arange(n)
    before = score(identity)
    features = torch.cat([gate_up, down], dim=1)
    best = torch.argsort(features.sum(1), descending=True)
    best_score = score(best)
    if order == "score":
        return best, {"retained_before": before, "retained_after": best_score}
    if order != "cluster":
        raise ValueError(f"order must be 'cluster' or 'score', got {order!r}")
    if best_score < before:
        best, best_score = identity, before
    for _ in range(iters):
        centres = features[best].view(groups, block_size, -1).mean(1)
        dist = torch.cdist(features, centres)
        choices = torch.argsort(dist, dim=1)
        ranked = torch.gather(dist, 1, choices)
        regret = ranked[:, 1] - ranked[:, 0] if groups > 1 else ranked[:, 0]
        members = [[] for _ in range(groups)]
        choice_rows = choices.tolist()
        for j in torch.argsort(regret, descending=True).tolist():
            for g in choice_rows[j]:
                if len(members[g]) < block_size:
                    members[g].append(j)
                    break
        cand = torch.tensor([j for m in members for j in m])
        cand_score = score(cand)
        if cand_score <= best_score:
            break
        best, best_score = cand, cand_score
    return best, {"retained_before": before, "retained_after": best_score}


@torch.no_grad()
def permute_intermediate_(mlp, perm: torch.Tensor) -> None:
    """Reorder a SwiGLU MLP's intermediate neurons in place: rows of gate and up, columns
    of down (and gate/up biases if present). The MLP computes the same function."""
    perm = perm.to(mlp.down_proj.weight.device)
    for name in ("gate_proj", "up_proj"):
        lin = getattr(mlp, name)
        lin.weight.data = lin.weight.data[perm].contiguous()
        if getattr(lin, "bias", None) is not None:
            lin.bias.data = lin.bias.data[perm].contiguous()
    mlp.down_proj.weight.data = mlp.down_proj.weight.data[:, perm].contiguous()


def regroup_intermediate_neurons(model, batches, criterion, block_size, sparsity, *,
                                 layers: set[int] | None = None, iters: int = 6,
                                 order: str = "cluster") -> dict:
    """Apply `intermediate_permutation` to every decoder layer in `layers`, before pruning.

    Statistics come from one calibration pass over the model as it is (the dense
    model); the pruner collects its own afterwards, in the new order. `sparsity` is a
    float or a sparsity_profile dict. `criterion` "wanda" uses activation norms, any
    other uses magnitude. Returns {layer: info} plus "mean_before" / "mean_after".
    """
    stats = collect_calibration_stats(model, batches, layers=layers) if criterion == "wanda" else None
    out = {}
    for i, layer in enumerate(decoder_layers(model)):
        if layers is not None and i not in layers:
            continue
        mlp = layer.mlp
        s_gu, s_down = _layer_sparsity(sparsity, i)
        perm, info = intermediate_permutation(
            mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight, block_size, s_gu,
            down_sparsity=s_down, layer_stats=stats.act_norms.get(i) if stats else None, iters=iters,
            order=order)
        permute_intermediate_(mlp, perm)
        out[i] = info
    done = [v for v in out.values()]
    out["mean_before"] = sum(v["retained_before"] for v in done) / max(len(done), 1)
    out["mean_after"] = sum(v["retained_after"] for v in done) / max(len(done), 1)
    return out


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
def reconstruct_block_rows(weight, layout, gram, block_size, damp: float = 0.01) -> None:
    """Prune `weight` (the *dense* matrix, in place) to `layout` with a least-squares refit
    of the kept blocks, so the pruned matrix reproduces the dense matrix's outputs on
    the calibration inputs as closely as its support allows.

    For every block-row b (rows R_b, kept input columns S_b from the layout), the
    rows W[R_b, S_b] are set to argmin ||X W_S^T - X W_dense^T||_F, i.e.
    W_dense[R_b, :] H[:, S_b] H[S_b, S_b]^-1 with H = X^T X the calibration Gram
    matrix (damped by `damp` x mean diagonal, as SparseGPT does). This is the
    optimal-brain-surgeon / SparseGPT update for a fixed mask, and the block structure
    is what makes it cheap: all rows of a block-row share S_b, so it is one Cholesky
    per block-row (384 solves of 1024x1024 for a 50%-pruned Qwen3-1.7B gate_proj)
    instead of one per row. Dropped blocks stay exactly zero.

    Why it is needed (2026-11-04 H100 runs): one-shot block pruning of Qwen3-1.7B
    without a weight update collapses at 50% sparsity for every criterion and any
    block size >= 2 (block 1 = unstructured Wanda gives ppl 20; block 2 gives 172,
    block 8 gives 3.5e5).
    """
    K = weight.shape[1]
    H = gram.to(weight.device, torch.float32)
    H = H + damp * H.diagonal().mean() * torch.eye(K, device=H.device)
    W = weight.detach().float()
    out = torch.zeros_like(W)
    offsets = torch.arange(block_size, device=H.device)
    for b in range(layout.shape[0]):
        kept = layout[b].nonzero().flatten().to(H.device)
        if kept.numel() == 0:
            continue  # whole block-row dropped: nothing to refit
        S = (kept[:, None] * block_size + offsets[None, :]).flatten()
        r0 = b * block_size
        rhs = (W[r0:r0 + block_size] @ H[:, S]).T.contiguous()  # (k, bs)
        H_SS = H[S][:, S]
        try:
            sol = torch.cholesky_solve(rhs, torch.linalg.cholesky(H_SS))
        except torch.linalg.LinAlgError:
            sol = torch.linalg.solve(H_SS, rhs)
        out[r0:r0 + block_size, S] = sol.T
    weight.copy_(out.to(weight.dtype))


@torch.no_grad()
def prune_hf_mlps_in_place(model, criterion, block_size, sparsity, *, shared=True,
                           stats: CalibStats | None = None, seed: int = 0,
                           layers: set[int] | None = None, selection: str = "matrix",
                           reconstruct: bool = False) -> dict:
    """Zero the dropped blocks of every MLP weight in place. Returns kept-parameter stats.

    `layers` restricts pruning to those decoder-layer indices (ablation studies);
    the kept fraction is then over the pruned layers only. `reconstruct` refits the
    kept blocks by least squares on the calibration Gram matrices
    (reconstruct_block_rows; needs collect_calibration_stats(need_grams=True)).
    The down projection is refitted against the *dense* model's intermediate
    activations, not the pruned gate/up's; a sequential pass would be better.
    """
    if reconstruct and (stats is None or not stats.grams):
        raise ValueError("reconstruct needs collect_calibration_stats(..., need_grams=True)")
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
        for name, w, lay in zip(PROJECTIONS, ws, layouts):
            if reconstruct:  # prunes and refits from the dense weight
                gram = stats.grams[i]["down_in" if name == "down_proj" else "mlp_in"]
                reconstruct_block_rows(w, lay, gram, block_size)
            else:
                w.mul_(layout_to_mask(lay, block_size).to(w.device, w.dtype))
            kept += int(lay.sum()) * block_size * block_size
            total += w.numel()
    return {"kept_params": kept, "total_params": total, "kept_fraction": kept / total}


def prune_hf_mlps_sequential(model, batches, criterion, block_size, sparsity, *, shared=True,
                             seed: int = 0, layers: set[int] | None = None,
                             selection: str = "matrix", need_grads: bool = False) -> dict:
    """Layer-propagated prune-and-refit (the SparseGPT protocol at block granularity).

    Decoder layers are processed in order. For each one, the calibration batches
    are run through the model *as pruned so far*, so the Gram matrices see the
    activations the pruned network actually produces; gate/up are pruned and
    refitted on them, then the batches run again so down_proj is refitted against
    the pruned gate/up's output. Layouts are chosen from the same propagated
    statistics. `batches` must be re-iterable (a list). Two calibration passes per
    layer: 56 forwards of the calibration set for Qwen3-1.7B. `sparsity` is one
    float for every weight or a sparsity_profile dict, layer -> (gate/up, down).
    """
    kept = total = 0
    for i, layer in enumerate(decoder_layers(model)):
        if layers is not None and i not in layers:
            continue
        mlp = layer.mlp
        ws = [getattr(mlp, n).weight for n in PROJECTIONS]
        stats = collect_calibration_stats(model, batches, need_grads=need_grads,
                                          need_grams=True, layers={i})
        s_gu, s_down = _layer_sparsity(sparsity, i)
        with torch.no_grad():
            layouts = mlp_layouts(
                *ws, criterion, block_size, s_gu, shared=shared, down_sparsity=s_down,
                layer_stats=stats.act_norms.get(i), layer_grads=stats.grads.get(i),
                generator=_layer_generator(seed, i), selection=selection,
            )
            gram_in = stats.grams[i]["mlp_in"]
            reconstruct_block_rows(ws[0], layouts[0], gram_in, block_size)
            reconstruct_block_rows(ws[1], layouts[1], gram_in, block_size)
        del stats
        stats_down = collect_calibration_stats(model, batches, need_grams=True, layers={i})
        with torch.no_grad():
            reconstruct_block_rows(ws[2], layouts[2], stats_down.grams[i]["down_in"], block_size)
        del stats_down
        for w, lay in zip(ws, layouts):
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


@torch.no_grad()
def prune_two_four_in_place(model, stats: CalibStats, layers: set[int] | None = None) -> dict:
    """The 2:4 control: in every MLP weight of `layers`, of each four consecutive input
    features of a row keep the two with the highest Wanda score |w| * ||x||, zero the
    other two. The pattern NVIDIA's cuSPARSELt accelerates; exactly 50%, no refit.
    Returns {parameter name: bool mask of kept entries}.
    """
    masks = {}
    for i, layer in enumerate(decoder_layers(model)):
        if layers is not None and i not in layers:
            continue
        norms = stats.act_norms[i]
        for name in PROJECTIONS:
            w = getattr(layer.mlp, name).weight
            n = norms["down_in" if name == "down_proj" else "mlp_in"].to(w.device, torch.float32)
            score = (w.float().abs() * n[None, :]).view(w.shape[0], w.shape[1] // 4, 4)
            top = score.argsort(dim=-1, descending=True, stable=True)[..., :2]
            mask = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, top, True).view_as(w)
            w.mul_(mask)
            masks[f"model.layers.{i}.mlp.{name}.weight"] = mask
    return masks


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


LAYOUTS_FILE = "spartan_layouts.pt"  # written by scripts/heal.py --save


def load_saved_layouts(directory, *, model_name: str | None = None,
                       block_size: int | None = None) -> tuple[dict[str, torch.Tensor], int]:
    """The block layouts a recovery run saved (scripts/heal.py --save DIR), for timing the
    model whose accuracy is quoted. Returns ({"model.layers.<i>.mlp.<proj>": bool layout},
    block size). Layers the run kept dense have no entry.

    `model_name` and `block_size`, when given, must match what the run recorded; a
    mismatch raises before anything is patched, like a checkpoint's metadata does.
    """
    path = Path(directory) / LAYOUTS_FILE
    rec = torch.load(path, map_location="cpu", weights_only=True)
    saved_bs = int(rec["block_size"])
    saved_model = rec.get("args", {}).get("model")
    if block_size is not None and int(block_size) != saved_bs:
        raise ValueError(f"{path}: saved block size {saved_bs}, expected {block_size}")
    if model_name is not None and saved_model is not None and saved_model != model_name:
        raise ValueError(f"{path}: layouts are for {saved_model!r}, expected {model_name!r}")
    if not rec["layouts"]:
        raise ValueError(f"{path}: no layouts (a dense or 2:4 run)")
    # heal.py names a layout after the parameter ("...mlp.down_proj.weight"); the patcher
    # looks it up by module ("...mlp.down_proj").
    return {k.removesuffix(".weight"): v.bool() for k, v in rec["layouts"].items()}, saved_bs


def patch_mlps_from_layouts(model, layouts: dict[str, torch.Tensor], block_size: int,
                            impl: str = "io_aware", **kwargs) -> list[SwiGLUMLP]:
    """Swap in a SwiGLUMLP of `impl` for every layer that has saved layouts and install
    them; layers without layouts keep their dense HF MLP (cuBLAS), as in the model the
    layouts came from. Call sparsify_model() afterwards.

    Each projection's recorded sparsity is its layout's own dropped fraction, so a fresh
    model patched from the same layouts validates against a checkpoint of this one.
    """
    hidden, inter = mlp_dims(model)
    patched = []
    for i, layer in enumerate(decoder_layers(model)):
        keys = [f"model.layers.{i}.mlp.{name}" for name in PROJECTIONS]
        have = [k in layouts for k in keys]
        if not any(have):
            continue
        if not all(have):
            raise ValueError(f"layer {i}: layouts for only {[k for k, h in zip(keys, have) if h]}")
        gate_l, up_l, down_l = (layouts[k] for k in keys)
        shared = bool(torch.equal(gate_l, up_l))
        hf = layer.mlp
        ref = hf.gate_proj.weight
        new = SwiGLUMLP(hidden, inter, impl, block_size=block_size, sparsity=0.0, seed=3 * i,
                        shared_gate_up=shared, device=ref.device, dtype=ref.dtype, **kwargs)
        with torch.no_grad():
            for name in PROJECTIONS:
                getattr(new, name).weight.copy_(getattr(hf, name).weight)
        new.set_layouts(gate_l, down_l, kind="custom", up_layout=None if shared else up_l)
        for name, layout in zip(PROJECTIONS, (gate_l, up_l, down_l)):
            getattr(new, name).sparsity = 1.0 - float(layout.float().mean())
        layer.mlp = new
        patched.append(new)
    unknown = set(layouts) - {f"model.layers.{i}.mlp.{n}" for i in range(len(decoder_layers(model)))
                              for n in PROJECTIONS}
    if unknown:
        raise ValueError(f"layouts for modules this model does not have: {sorted(unknown)[:3]}")
    return patched


@torch.no_grad()
def narrow_mlps_(model, sparsity: float, *, group: int = 64, seed: int = 0,
                 layers: set[int] | None = None) -> dict[int, torch.Tensor]:
    """The dropped-neuron control, for timing: remove whole intermediate neurons from the
    HF MLPs in groups of `group`, leaving a dense MLP of width about (1 - sparsity) x the
    original that runs on cuBLAS with no sparse kernel. The groups are chosen at random
    per layer (speed only; scripts/heal.py --structure neurons chooses them by score).

    Removes the same share of MLP parameters as block layouts at `sparsity`: gate and up
    lose rows, down loses the matching columns. Returns {layer: kept neuron indices}.
    """
    _, inter = mlp_dims(model)
    if inter % group:
        raise ValueError(f"intermediate size {inter} is not a multiple of the group {group}")
    n_groups = inter // group
    keep_groups = max(1, round((1.0 - sparsity) * n_groups))
    kept = {}
    for i, layer in enumerate(decoder_layers(model)):
        if layers is not None and i not in layers:
            continue
        mlp = layer.mlp
        if isinstance(mlp, SwiGLUMLP):
            raise RuntimeError("narrow_mlps_ works on the unpatched HF MLPs")
        order = torch.randperm(n_groups, generator=_layer_generator(seed, i))[:keep_groups]
        idx = (order.sort().values[:, None] * group + torch.arange(group)[None, :]).reshape(-1)
        for name in PROJECTIONS:
            old = getattr(mlp, name)
            w = old.weight
            sel = idx.to(w.device)
            new_w = w[:, sel] if name == "down_proj" else w[sel]
            new = nn.Linear(new_w.shape[1], new_w.shape[0], bias=old.bias is not None,
                            device=w.device, dtype=w.dtype)
            new.weight.copy_(new_w)
            if old.bias is not None:
                new.bias.copy_(old.bias if name == "down_proj" else old.bias[sel])
            setattr(mlp, name, new)
        kept[i] = idx
    return kept


def apply_timing_condition(model, impl: str, *, block_size: int = 64, sparsity: float = 0.5,
                           seed: int = 0, shared_gate_up: bool = True, structure: str = "blocks",
                           layouts: dict[str, torch.Tensor] | None = None, **kwargs) -> None:
    """Put one timing condition's MLPs into `model` (the timing scripts' shared build step;
    sparsify_model() still has to be called). Exactly one of:

    * layouts given: `impl` MLPs on the saved layouts, the other layers left dense;
    * structure="neurons": the dense HF MLPs narrowed (impl must be "dense");
    * otherwise: every MLP patched with `impl` on a random layout, or nothing for "dense".
    """
    if structure not in ("blocks", "neurons"):
        raise ValueError(f"structure must be blocks or neurons, got {structure!r}")
    if layouts is not None:
        if impl not in ("io_aware", "masked") or structure != "blocks":
            raise ValueError("saved layouts need impl io_aware or masked and structure blocks")
        patch_mlps_from_layouts(model, layouts, block_size, impl, **kwargs)
    elif structure == "neurons":
        if impl != "dense":
            raise ValueError("structure neurons is a dense MLP of reduced width: use impl dense")
        narrow_mlps_(model, sparsity, group=block_size, seed=seed)
    elif impl != "dense":
        patch_mlps(model, impl, block_size=block_size, sparsity=sparsity, seed=seed,
                   shared_gate_up=shared_gate_up, **kwargs)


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
