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
else and 4x2048 activations fits an 80 GB card. `--save DIR` writes the final bf16 model,
the tokenizer and the block layouts there (for downstream evaluation and for timing the
model whose perplexity is quoted); nothing is written during the run.

Recovery options (2026-11-06, the accuracy work). The defaults above are the first
recipe; each of these changes one thing about it:

- `--data fineweb-edu` trains (and calibrates) on a FineWeb-Edu sample instead of
  WikiText-2 train, so the WikiText-2 test perplexity is out of domain and a dense
  model does not improve on it just by being fine-tuned. The first `--max-windows`
  FineWeb windows are held out and scored as a second, in-distribution number.
- `--distill` replaces the next-token loss with KL(teacher || student) on the logits.
  The teacher is the unpruned `--model` unless `--teacher` names another one (a
  smaller dense student distilled from the same teacher is the fair control).
  `--ce-weight` adds the next-token loss back in.
- `--train-scope layers` also trains attention and the norms of every decoder layer.
- `--gradual-until F` skips the one-shot prune and refit: the model starts dense and
  the block sparsity follows a cubic schedule to `--sparsity` over the first F of the
  steps, with the layout re-chosen from current weights and activations every
  `--gradual-every` steps. A dropped block never comes back.
- `--eval-every N` scores a few test windows during the run, for a curve.
- `--hidden-weight W` adds W times the mean relative squared error between the
  student's and the teacher's decoder-layer outputs to the distillation loss, so the
  student gets a gradient at every layer, not only through the logits.
- `--depth-span S` and `--down-shift D` make the sparsity non-uniform at the same
  parameter budget (`patch.sparsity_profile`): with S the sparsity rises linearly
  with depth from `--sparsity` - S/2 to + S/2; with D the down projection is pruned
  at `--sparsity` - D and gate/up at + D/2. Both apply to one-shot and gradual runs.

- `--regroup-neurons` reorders each pruned MLP's intermediate neurons before any block
  is chosen (`patch.regroup_intermediate_neurons`): the same order for gate and up
  rows and down columns, so the model computes the same function and the kernel pays
  nothing, but neurons that agree on which hidden blocks matter share a block.

Calibration vs. training windows: `calibration_batches` draws `nsamples` windows
from a seeded permutation of the train split; the heal samples its batches from the
remaining windows of that same permutation, so the two sets are disjoint.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from spartan.data.text import (
    calibration_batches,
    load_text,
    perplexity,
    stream_token_windows,
    tokenize_to_chunks,
)
from spartan.layers.masks import layout_to_mask
from spartan.models.patch import (
    PROJECTIONS,
    _layer_generator,
    collect_calibration_stats,
    decoder_layers,
    load_qwen3,
    mlp_layouts,
    prune_hf_mlps_sequential,
    prune_two_four_in_place,
    regroup_intermediate_neurons,
    sparsity_profile,
)
from spartan.training.timing import MLPTimer

FIELDS = ["model", "criterion", "block_size", "sparsity", "skip_layers", "protocol",
          "ppl_dense", "ppl_pruned", "ppl_healed", "steps", "lr", "batch_size", "seq_len",
          "train_tokens", "n_windows", "seconds", "gpu",
          # recovery options; ppl_* above are WikiText-2 test, ppl_heldout_* are held-out
          # windows of the training source when that is not WikiText-2
          "train_data", "loss", "teacher", "ppl_teacher", "kd_temp", "ce_weight", "train_scope",
          "gradual_until", "other_lr_scale", "kept_fraction", "ppl_heldout_dense", "ppl_heldout_healed",
          "ppl_heldout_teacher", "curve", "depth_span", "down_shift", "hidden_weight",
          # the accuracy round of 2026-11-13: retained_* is the share of the block score a
          # top-k layout keeps before and after the neurons are regrouped (mean over layers)
          "seed", "regroup_neurons", "retained_before", "retained_after", "saved_to", "structure"]


@dataclass
class GradualPruning:
    """Block sparsity raised during the fine-tune on the cubic schedule of Zhu and Gupta
    (2017): s(t) = s_final * (1 - (1 - t / end_step)^3), updated every `every` steps.
    `profile` holds each layer's final (gate/up, down) sparsity (patch.sparsity_profile),
    so a non-uniform target rises on the same schedule everywhere."""

    profile: dict
    end_step: int
    every: int
    calib: list
    criterion: str
    layers: set

    def fraction_at(self, step: int) -> float:
        frac = min(step / self.end_step, 1.0)
        return 1.0 - (1.0 - frac) ** 3

    def sparsity_at(self, step: int) -> dict:
        f = self.fraction_at(step)
        return {i: (f * gu, f * dn) for i, (gu, dn) in self.profile.items()}


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      temp: float = 1.0) -> torch.Tensor:
    """KL(teacher || student) averaged over token positions, in float32, times temp^2."""
    vocab = student_logits.shape[-1]
    s = F.log_softmax(student_logits.reshape(-1, vocab).float() / temp, dim=-1)
    t = F.softmax(teacher_logits.reshape(-1, vocab).float() / temp, dim=-1)
    return F.kl_div(s, t, reduction="batchmean") * temp * temp


def hidden_state_loss(student_states, teacher_states) -> torch.Tensor:
    """Mean over decoder layers of the student layer output's relative squared error
    against the teacher's, sum((hs - ht)^2) / sum(ht^2), so every layer counts the same
    whatever the scale of its residual stream."""
    total = torch.zeros((), device=teacher_states[0].device)
    for hs, ht in zip(student_states, teacher_states):
        hs, ht = hs.float(), ht.float()
        total = total + (hs - ht).pow(2).sum() / ht.pow(2).sum().clamp_min(1e-6)
    return total / len(student_states)


def distill_backward(model, teacher, batch: torch.Tensor, temp: float = 1.0,
                     ce_weight: float = 0.0, hidden_weight: float = 0.0) -> torch.Tensor:
    """Backpropagate the distillation loss of one batch; returns its (detached) value.

    The gradient is the one `distillation_loss(model(batch).logits, teacher(batch).logits)`
    gives (plus `ce_weight` times the next-token loss, plus `hidden_weight` times
    `hidden_state_loss` over the decoder layers' outputs), but the vocabulary-sized
    tensors exist for one sequence at a time. The decoder runs once with its graph
    kept; the output head and the loss then run sequence by sequence on a detached
    copy of the final hidden states, each backward adding to that copy's gradient,
    and one last backward pushes the summed gradient through the decoder. At 4 x 2048
    tokens and a 152k vocabulary this is 1.2 GB per logit tensor instead of 5 GB, and
    about 35 GB less at the peak.
    """
    want_states = bool(hidden_weight)
    with torch.no_grad():
        t_out = teacher.model(input_ids=batch, output_hidden_states=want_states)
    s_out = model.model(input_ids=batch, output_hidden_states=want_states)
    teacher_hidden, hidden = t_out.last_hidden_state, s_out.last_hidden_state
    h_loss = None
    if want_states:  # [0] is the embedding output, identical and untrained
        h_loss = hidden_weight * hidden_state_loss(s_out.hidden_states[1:], t_out.hidden_states[1:])
    leaf = hidden.detach().requires_grad_(True)
    n = batch.shape[0]
    total = torch.zeros((), device=batch.device)
    for b in range(n):
        with torch.no_grad():
            teacher_logits = teacher.lm_head(teacher_hidden[b])
        logits = model.lm_head(leaf[b])
        loss = distillation_loss(logits, teacher_logits, temp)
        if ce_weight:
            loss = loss + ce_weight * F.cross_entropy(logits[:-1].float(), batch[b, 1:])
        loss = loss / n
        loss.backward()
        total += loss.detach().float()
        del teacher_logits, logits, loss
    if h_loss is None:
        hidden.backward(leaf.grad)
    else:
        torch.autograd.backward([hidden, h_loss], [leaf.grad, None])
        total += h_loss.detach().float()
    return total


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
         seed: int = 0, log_every: int = 20, teacher=None, kd_temp: float = 1.0,
         ce_weight: float = 0.0, hidden_weight: float = 0.0, train_scope: str = "mlp",
         gradual: GradualPruning | None = None, eval_every: int = 0, eval_fn=None,
         curve: list | None = None, other_lr_scale: float = 1.0,
         selection: str = "matrix", element_masks: dict | None = None) -> float:
    """Fine-tune with the block layout enforced; returns the final step's loss.

    `layouts_by_param` maps a parameter name (as in `model.named_parameters()`) to its
    block layout; parameters without an entry (e.g. the dense early layers) train
    unmasked. `element_masks` maps a parameter name to a bool mask of its kept entries
    instead, for patterns that are not block layouts (the 2:4 control). `selection` is
    passed to the layout choice of gradual pruning ("neurons": the dropped-neuron
    control). With `gradual`, the MLP weights of `gradual.layers` start with every
    block kept and lose blocks on its schedule instead. `train_scope` "mlp" trains the
    MLP weights only, "layers" everything inside the decoder layers. With `teacher`
    the loss is the logit distillation loss (plus `ce_weight` times the next-token
    loss). With `train_scope` "layers", the non-MLP weights train at `other_lr_scale`
    times the learning rate (they are not pruned, so they start at their optimum).
    Trained weights are held in fp32 and returned to their original dtype.
    """
    if train_scope not in ("mlp", "layers"):
        raise ValueError(f"train_scope must be 'mlp' or 'layers', got {train_scope!r}")
    marker = ".mlp." if train_scope == "mlp" else ".layers."
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda)
    params = dict(model.named_parameters())
    orig_dtypes = {}
    trainable = []
    for name, p in params.items():
        p.requires_grad_(marker in name)
        if p.requires_grad:
            orig_dtypes[name] = p.dtype
            p.data = p.data.float()
            trainable.append(p)

    masks = {}    # name -> bool tensor, True where the block is kept
    dropped = {}  # name -> its complement, kept in step with masks
    hooks = []
    if gradual is not None:
        if layouts_by_param:
            raise ValueError("gradual pruning starts dense: pass no layouts")
        layouts_by_param = {
            f"model.layers.{i}.mlp.{n}.weight": None for i in sorted(gradual.layers) for n in PROJECTIONS
        }
    for name, layout in layouts_by_param.items():
        p = params[name]
        mask = (torch.ones_like(p, dtype=torch.bool) if layout is None
                else layout_to_mask(layout, block_size).to(device, torch.bool))
        masks[name] = mask
        dropped[name] = ~mask
        hooks.append(p.register_hook(lambda g, m=mask: g * m))
    for name, mask in (element_masks or {}).items():
        mask = mask.to(device, torch.bool)
        masks[name] = mask
        dropped[name] = ~mask
        hooks.append(params[name].register_hook(lambda g, m=mask: g * m))

    @torch.no_grad()
    def remask():
        for name, d in dropped.items():
            params[name].masked_fill_(d, 0.0)

    def raise_sparsity(sparsity: dict) -> None:
        """Re-choose every gradual layer's layout at `sparsity[i]` (gate/up, down) from
        current weights and activations; blocks already dropped are zero, so they score
        last and stay out."""
        with autocast():
            stats = collect_calibration_stats(model, gradual.calib, layers=gradual.layers)
        with torch.no_grad():
            layers = decoder_layers(model)
            for i in sorted(gradual.layers):
                ws = [getattr(layers[i].mlp, n).weight for n in PROJECTIONS]
                s_gu, s_down = sparsity[i]
                layouts = mlp_layouts(*ws, gradual.criterion, block_size, s_gu, shared=True,
                                      selection=selection, down_sparsity=s_down, layer_stats=stats.act_norms.get(i),
                                      generator=_layer_generator(seed, i))
                for n, layout in zip(PROJECTIONS, layouts):
                    name = f"model.layers.{i}.mlp.{n}.weight"
                    masks[name] &= layout_to_mask(layout, block_size).to(device, torch.bool)
                    dropped[name].copy_(~masks[name])
        remask()

    remask()  # the pruned weights are already zero there; this is a no-op guard
    model.train()
    groups = [{"params": [p for n, p in params.items() if p.requires_grad and ".mlp." in n], "scale": 1.0},
              {"params": [p for n, p in params.items() if p.requires_grad and ".mlp." not in n],
               "scale": other_lr_scale}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=(0.9, 0.95),
                            weight_decay=weight_decay, fused=cuda)
    timer = MLPTimer([layer.mlp for layer in decoder_layers(model)])
    g = torch.Generator().manual_seed(seed + 1)
    loss_val = float("nan")
    for step in range(steps):
        if gradual is not None and step and step % gradual.every == 0 and step <= gradual.end_step:
            raise_sparsity(gradual.sparsity_at(step))
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, schedule, warmup) * group["scale"]
        idx = torch.randint(0, train_chunks.shape[0], (batch_size,), generator=g)
        batch = train_chunks[idx].to(device, non_blocking=True)
        with timer.step():
            with autocast():
                if teacher is None:
                    loss = model(input_ids=batch, labels=batch).loss
                    loss.backward()
                else:
                    loss = distill_backward(model, teacher, batch, kd_temp, ce_weight, hidden_weight)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            remask()
        if step % log_every == 0 or step == steps - 1:
            loss_val = loss.item()
            print(f"step {step} loss {loss_val:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"ms/step {timer.step_ms[-1]:.1f} mlp {timer.mlp_ms[-1]:.1f}", flush=True)
        if eval_every and eval_fn is not None and (step + 1) % eval_every == 0 and step + 1 < steps:
            with autocast():
                ppl = eval_fn()
            if curve is not None:
                curve.append((step + 1, round(ppl, 2)))
            print(f"step {step + 1} eval ppl {ppl:.2f}", flush=True)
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
    p.add_argument("--data", default="wikitext2", choices=["wikitext2", "fineweb-edu"],
                   help="training and calibration text; evaluation is always WikiText-2 test")
    p.add_argument("--train-tokens", type=int, default=20_000_000,
                   help="size of the fineweb-edu pool (held-out windows come off its front)")
    p.add_argument("--cache-dir", default="results/token_cache")
    p.add_argument("--distill", action="store_true", help="logit distillation from a dense teacher")
    p.add_argument("--teacher", default=None, help="teacher model name (default: the unpruned --model)")
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--ce-weight", type=float, default=0.0,
                   help="weight of the next-token loss added to the distillation loss")
    p.add_argument("--hidden-weight", type=float, default=0.0,
                   help="with --distill: weight of the hidden-state loss over the decoder layers")
    p.add_argument("--train-scope", default="mlp", choices=["mlp", "layers"])
    p.add_argument("--other-lr-scale", type=float, default=1.0,
                   help="learning-rate multiplier for the non-MLP weights of --train-scope layers")
    p.add_argument("--gradual-until", type=float, default=0.0,
                   help="fraction of the steps over which sparsity rises from 0 (0: one-shot prune and refit)")
    p.add_argument("--gradual-every", type=int, default=25)
    p.add_argument("--depth-span", type=float, default=0.0,
                   help="sparsity rises linearly with depth by this much across the pruned layers")
    p.add_argument("--down-shift", type=float, default=0.0,
                   help="down_proj pruned at sparsity - D, gate/up at sparsity + D/2 (same budget)")
    p.add_argument("--eval-every", type=int, default=0, help="score 8 test windows every N steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--regroup-neurons", action="store_true",
                   help="reorder each pruned MLP's intermediate neurons before pruning so that "
                        "blocks hold neurons with similar scores (function-preserving)")
    p.add_argument("--structure", default="blocks", choices=["blocks", "neurons", "two-four"],
                   help="what is removed: blocks (the project's layouts), whole intermediate neurons "
                        "in groups of the block size (a narrower dense MLP, the no-kernel control), "
                        "or 2 of every 4 inputs (the cuSPARSELt pattern; sparsity must be 0.5, one-shot)")
    p.add_argument("--save", default="", help="directory for the final model, tokenizer and layouts")
    p.add_argument("--out", default="results/heal_h100.csv")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        with out.open() as f:
            if next(csv.reader(f)) != FIELDS:
                raise SystemExit(f"{out} has an older column set; write to a new file")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cuda = device == "cuda"
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    model, tok = load_qwen3(args.model, device=device)
    eval_chunks = tokenize_to_chunks(load_text("wikitext2", "test"), tok, args.seq_len)
    n_windows = min(args.max_windows, len(eval_chunks))
    heldout = None
    if args.data == "wikitext2":
        train_all = tokenize_to_chunks(load_text("wikitext2", "train"), tok, args.seq_len)
    else:
        pool = stream_token_windows(tok, args.seq_len, args.train_tokens, args.cache_dir)
        heldout, train_all = pool[:args.max_windows], pool[args.max_windows:]
    # Same seeded permutation as calibration_batches: the first nsamples windows calibrate
    # the refit, the rest are the healing pool.
    perm = torch.randperm(train_all.shape[0], generator=torch.Generator().manual_seed(args.seed))
    train_chunks = train_all[perm[args.nsamples:]]
    batches = list(calibration_batches(train_all, args.nsamples, args.batch_size, args.seed))
    print(f"windows: eval {n_windows}, calibration {args.nsamples}, heal pool {train_chunks.shape[0]}"
          f" ({args.data})", flush=True)

    def score(m, chunks=eval_chunks, windows=args.max_windows):
        return perplexity(m, chunks, args.batch_size, windows)

    t0 = time.time()
    ppl_dense = score(model)
    ppl_heldout_dense = score(model, heldout) if heldout is not None else float("nan")
    print(f"ppl dense {ppl_dense:.2f} heldout {ppl_heldout_dense:.2f} ({time.time() - t0:.0f}s)", flush=True)

    teacher, teacher_name = None, ""
    ppl_teacher = ppl_heldout_teacher = float("nan")
    if args.distill:
        teacher_name = args.teacher or args.model
        if teacher_name == args.model:
            teacher = copy.deepcopy(model)
            ppl_teacher, ppl_heldout_teacher = ppl_dense, ppl_heldout_dense
        else:
            teacher, _ = load_qwen3(teacher_name, device=device)
            ppl_teacher = score(teacher)
            ppl_heldout_teacher = score(teacher, heldout) if heldout is not None else float("nan")
        teacher.eval()
        for tp in teacher.parameters():
            tp.requires_grad_(False)
        print(f"teacher {teacher_name}: ppl {ppl_teacher:.2f} heldout {ppl_heldout_teacher:.2f}", flush=True)

    n_layers = len(decoder_layers(model))
    pruned_layers = set(range(args.skip_layers, n_layers))
    profile = sparsity_profile(args.sparsity, pruned_layers, depth_span=args.depth_span,
                               down_shift=args.down_shift)
    if args.depth_span or args.down_shift:
        lo, hi = profile[min(pruned_layers)], profile[max(pruned_layers)]
        print(f"sparsity profile: layer {min(pruned_layers)} gate/up {lo[0]:.3f} down {lo[1]:.3f}, "
              f"layer {max(pruned_layers)} gate/up {hi[0]:.3f} down {hi[1]:.3f}", flush=True)
    if args.structure == "two-four" and (args.sparsity != 0.5 or args.gradual_until > 0
                                         or args.depth_span or args.down_shift):
        raise SystemExit("--structure two-four is uniform 50%, one-shot")
    selection = "neurons" if args.structure == "neurons" else "matrix"
    element_masks = None
    retained_before = retained_after = ""
    if args.structure == "neurons" and args.sparsity:
        # strongest neurons first, so each group of block_size is a rank band of neurons
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            regroup_intermediate_neurons(model, batches, args.criterion, args.block_size, profile,
                                         layers=pruned_layers, order="score")
        print("dropped-neuron control: intermediate neurons sorted by score", flush=True)
    elif args.regroup_neurons and args.sparsity:
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            regroup = regroup_intermediate_neurons(model, batches, args.criterion, args.block_size,
                                                   profile, layers=pruned_layers)
        retained_before = round(regroup["mean_before"], 4)
        retained_after = round(regroup["mean_after"], 4)
        print(f"regrouped intermediate neurons: retained block score {retained_before} -> "
              f"{retained_after} (mean over {len(pruned_layers)} layers, {time.time() - t0:.0f}s); "
              f"ppl after regrouping {score(model):.2f} (dense {ppl_dense:.2f})", flush=True)
    gradual = None
    if args.sparsity == 0:
        # Dense control: no pruning, the same fine-tune on the same windows. It is what a
        # pruned model's healed perplexity has to be compared with, because a few hundred
        # in-domain steps lower the dense model's WikiText-2 perplexity too.
        layouts, ppl_pruned, protocol = {}, ppl_dense, "dense control"
        print("sparsity 0: dense control, nothing pruned", flush=True)
    elif args.gradual_until > 0:
        end = max(args.gradual_every,
                  round(args.steps * args.gradual_until / args.gradual_every) * args.gradual_every)
        if end >= args.steps:
            raise SystemExit("--gradual-until leaves no steps at the final sparsity")
        gradual = GradualPruning(profile, end, args.gradual_every, batches, args.criterion,
                                 pruned_layers)
        layouts, ppl_pruned, protocol = {}, float("nan"), "gradual"
        print(f"gradual pruning ({args.structure}): cubic schedule to {args.sparsity} at step {end}, "
              f"layout re-chosen every {args.gradual_every} steps", flush=True)
    elif args.structure == "two-four":
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            stats = collect_calibration_stats(model, batches, layers=pruned_layers)
        element_masks = prune_two_four_in_place(model, stats, pruned_layers)
        del stats
        layouts, ppl_pruned, protocol = {}, score(model), "two-four one-shot"
        print(f"ppl pruned {ppl_pruned:.2f} (2:4, {len(element_masks)} weights, no refit)", flush=True)
    else:
        t0 = time.time()
        info = prune_hf_mlps_sequential(model, batches, args.criterion, args.block_size, profile,
                                        shared=True, seed=args.seed, layers=pruned_layers,
                                        selection=selection)
        layouts = layouts_from_pruned_weights(model, args.block_size, pruned_layers)
        print(f"pruned: kept fraction {info['kept_fraction']:.3f} over {len(pruned_layers)} layers, "
              f"{len(layouts)} masked weights ({time.time() - t0:.0f}s)", flush=True)
        ppl_pruned, protocol = score(model), "sequential"
        print(f"ppl pruned {ppl_pruned:.2f}", flush=True)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    curve: list = []
    t0 = time.time()
    final_loss = heal(model, train_chunks, layouts, args.steps, args.lr, args.batch_size,
                      block_size=args.block_size, schedule=args.schedule, warmup=args.warmup,
                      weight_decay=args.weight_decay, seed=args.seed, teacher=teacher,
                      kd_temp=args.kd_temp, ce_weight=args.ce_weight, hidden_weight=args.hidden_weight,
                      train_scope=args.train_scope,
                      gradual=gradual, eval_every=args.eval_every, other_lr_scale=args.other_lr_scale,
                      eval_fn=lambda: score(model, windows=8), curve=curve,
                      selection=selection, element_masks=element_masks)
    seconds = round(time.time() - t0, 1)
    peak = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0
    print(f"healed: final loss {final_loss:.4f}, {seconds}s, peak {peak:.1f} GB", flush=True)
    ppl_healed = score(model)
    ppl_heldout_healed = score(model, heldout) if heldout is not None else float("nan")
    print(f"ppl healed {ppl_healed:.2f} heldout {ppl_heldout_healed:.2f}", flush=True)

    kept_fraction = 1.0
    if element_masks:
        kept_fraction = (sum(int(m.sum()) for m in element_masks.values())
                         / sum(m.numel() for m in element_masks.values()))
    elif args.sparsity:
        final = layouts_from_pruned_weights(model, args.block_size, pruned_layers)
        kept_fraction = sum(int(v.sum()) for v in final.values()) / sum(v.numel() for v in final.values())
        print(f"kept fraction of pruned layers' blocks {kept_fraction:.3f}", flush=True)

    if args.save:
        save_dir = Path(args.save)
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        final_layouts = (layouts_from_pruned_weights(model, args.block_size, pruned_layers)
                         if args.sparsity else {})
        torch.save({"layouts": final_layouts, "block_size": args.block_size, "args": vars(args)},
                   save_dir / "spartan_layouts.pt")
        print(f"saved model, tokenizer and {len(final_layouts)} layouts to {save_dir}", flush=True)

    row = dict(model=args.model, criterion=args.criterion, block_size=args.block_size,
               sparsity=args.sparsity, skip_layers=args.skip_layers, protocol=protocol,
               ppl_dense=ppl_dense, ppl_pruned=ppl_pruned, ppl_healed=ppl_healed,
               steps=args.steps, lr=args.lr, batch_size=args.batch_size, seq_len=args.seq_len,
               train_tokens=args.steps * args.batch_size * args.seq_len, n_windows=n_windows,
               seconds=seconds, gpu=gpu, train_data=args.data,
               loss="distill" if args.distill else "next-token", teacher=teacher_name,
               ppl_teacher=ppl_teacher, kd_temp=args.kd_temp if args.distill else "",
               ce_weight=args.ce_weight if args.distill else "", train_scope=args.train_scope,
               gradual_until=args.gradual_until, other_lr_scale=args.other_lr_scale,
               kept_fraction=round(kept_fraction, 4),
               ppl_heldout_dense=ppl_heldout_dense, ppl_heldout_healed=ppl_heldout_healed,
               ppl_heldout_teacher=ppl_heldout_teacher,
               curve=" ".join(f"{a}:{b}" for a, b in curve),
               depth_span=args.depth_span, down_shift=args.down_shift,
               hidden_weight=args.hidden_weight if args.distill else "",
               seed=args.seed, regroup_neurons=int(args.regroup_neurons),
               retained_before=retained_before, retained_after=retained_after, saved_to=args.save,
               structure=args.structure)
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
