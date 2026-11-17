"""CPU spec for scripts/heal.py: the heal loop trains only MLP weights and keeps the
pruned block layout exactly fixed."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from test_patch_cpu import BS, _tiny_qwen3, _tokens  # noqa: E402

from spartan.layers.masks import layout_to_mask  # noqa: E402
from spartan.models.patch import (  # noqa: E402
    collect_calibration_stats,
    decoder_layers,
    prune_hf_mlps_sequential,
    prune_two_four_in_place,
    regroup_intermediate_neurons,
)

_spec = importlib.util.spec_from_file_location(
    "heal", Path(__file__).resolve().parent.parent / "scripts" / "heal.py")
heal_mod = importlib.util.module_from_spec(_spec)
sys.modules["heal"] = heal_mod
_spec.loader.exec_module(heal_mod)


def _pruned_tiny_model():
    model = _tiny_qwen3()
    batches = [_tokens(), _tokens(n=2)]
    prune_hf_mlps_sequential(model, batches, "wanda", BS, 0.5, shared=True, seed=0, layers={1})
    return model


def test_layouts_from_pruned_weights_match_zero_blocks_of_pruned_layers_only():
    model = _pruned_tiny_model()
    layouts = heal_mod.layouts_from_pruned_weights(model, BS, {1})
    assert set(layouts) == {f"model.layers.1.mlp.{n}.weight" for n in ("gate_proj", "up_proj", "down_proj")}
    gate = layouts["model.layers.1.mlp.gate_proj.weight"]
    assert gate.shape == (96 // BS, 64 // BS) and gate.dtype == torch.bool
    assert gate.sum() == pytest.approx(gate.numel() / 2, abs=1)
    assert torch.equal(gate, layouts["model.layers.1.mlp.up_proj.weight"])  # shared gate/up layout
    w = decoder_layers(model)[1].mlp.gate_proj.weight
    assert torch.equal(w[layout_to_mask(gate, BS) == 0], torch.zeros(int((~gate).sum()) * BS * BS))


def test_heal_two_steps_keeps_dropped_blocks_zero_and_trains_only_mlps():
    model = _pruned_tiny_model()
    layouts = heal_mod.layouts_from_pruned_weights(model, BS, {1})
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    train_chunks = _tokens(n=6)

    loss = heal_mod.heal(model, train_chunks, layouts, steps=2, lr=1e-3, batch_size=2,
                         block_size=BS, warmup=1)

    assert torch.isfinite(torch.tensor(loss))
    params = dict(model.named_parameters())
    for name, layout in layouts.items():
        w = params[name]
        mask = layout_to_mask(layout, BS)
        assert torch.equal(w[mask == 0], torch.zeros_like(w[mask == 0]))
        assert not torch.equal(w, before[name])  # kept blocks moved
        assert w.dtype == before[name].dtype
    for name, p in params.items():
        if ".mlp." in name:
            assert not torch.equal(p, before[name])
        else:
            assert torch.equal(p, before[name])  # attention, norms, embeddings frozen
        assert p.requires_grad  # restored
    assert not model.training


def test_lr_schedule_warms_up_then_decays_to_zero():
    lr = heal_mod.lr_at
    assert lr(0, 100, 1.0, "cosine", 10) == pytest.approx(0.1)
    assert lr(9, 100, 1.0, "cosine", 10) == pytest.approx(1.0)
    assert lr(10, 100, 1.0, "cosine", 10) == pytest.approx(1.0)
    assert lr(55, 100, 1.0, "cosine", 10) == pytest.approx(0.5)
    assert lr(100, 100, 1.0, "cosine", 10) == pytest.approx(0.0)
    assert lr(50, 100, 1.0, "constant", 10) == 1.0


def test_distillation_loss_is_zero_for_identical_logits_and_positive_otherwise():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(2, 5, 11, generator=g)
    b = torch.randn(2, 5, 11, generator=g)
    assert heal_mod.distillation_loss(a, a).item() == pytest.approx(0.0, abs=1e-6)
    assert heal_mod.distillation_loss(a, b).item() > 0.01
    # KL(teacher || student) averaged over the 10 token positions
    ref = (b.softmax(-1) * (b.log_softmax(-1) - a.log_softmax(-1))).sum(-1).mean()
    assert heal_mod.distillation_loss(a, b).item() == pytest.approx(ref.item(), rel=1e-5)


def test_heal_with_a_teacher_pulls_the_student_toward_the_teachers_logits():
    import copy

    teacher = _tiny_qwen3()
    student = copy.deepcopy(teacher)
    batches = [_tokens(), _tokens(n=2)]
    prune_hf_mlps_sequential(student, batches, "wanda", BS, 0.5, shared=True, seed=0, layers={1})
    layouts = heal_mod.layouts_from_pruned_weights(student, BS, {1})
    x = _tokens(n=6)

    def gap():
        with torch.no_grad():
            return heal_mod.distillation_loss(student(input_ids=x).logits, teacher(input_ids=x).logits).item()

    before = gap()
    heal_mod.heal(student, x, layouts, steps=30, lr=3e-3, batch_size=6, block_size=BS, warmup=1,
                  schedule="constant", teacher=teacher)
    assert gap() < 0.7 * before
    for name, layout in layouts.items():  # layout still exactly enforced
        w = dict(student.named_parameters())[name]
        assert not w[layout_to_mask(layout, BS) == 0].any()


def test_train_scope_layers_also_trains_attention_but_not_embeddings():
    model = _pruned_tiny_model()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    heal_mod.heal(model, _tokens(n=6), {}, steps=2, lr=1e-3, batch_size=2, block_size=BS, warmup=1,
                  train_scope="layers")
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert any(".self_attn." in n for n in moved) and any(".mlp." in n for n in moved)
    assert all(".layers." in n for n in moved)  # embeddings and the final norm are frozen


def test_other_lr_scale_zero_freezes_the_non_mlp_weights_in_effect():
    model = _pruned_tiny_model()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    heal_mod.heal(model, _tokens(n=6), {}, steps=2, lr=1e-3, batch_size=2, block_size=BS, warmup=1,
                  train_scope="layers", other_lr_scale=0.0, weight_decay=0.0)
    for n, p in model.named_parameters():
        if ".layers." in n and ".mlp." not in n:
            assert torch.equal(p, before[n]), n
        elif ".mlp." in n:
            assert not torch.equal(p, before[n]), n


def test_gradual_pruning_reaches_the_target_and_never_restores_a_dropped_block():
    model = _tiny_qwen3()
    calib = [_tokens(), _tokens(n=2)]
    gradual = heal_mod.GradualPruning(profile={1: (0.5, 0.5)}, end_step=6, every=2, calib=calib,
                                      criterion="wanda", layers={1})
    at = lambda step: gradual.sparsity_at(step)[1][0]
    assert at(0) == 0.0 and at(6) == pytest.approx(0.5)
    assert 0.0 < at(2) < at(4) < 0.5
    assert at(4) > 0.5 * 4 / 6  # cubic: most of the pruning happens early
    assert gradual.sparsity_at(3)[1][1] == at(3)  # down follows the same schedule

    seen = []
    orig = heal_mod.layout_to_mask

    def spy(layout, block_size):
        seen.append(layout.clone())
        return orig(layout, block_size)

    heal_mod.layout_to_mask = spy
    try:
        heal_mod.heal(model, _tokens(n=6), {}, steps=8, lr=1e-3, batch_size=2, block_size=BS,
                      warmup=1, gradual=gradual)
    finally:
        heal_mod.layout_to_mask = orig

    layouts = heal_mod.layouts_from_pruned_weights(model, BS, {1})
    gate = layouts["model.layers.1.mlp.gate_proj.weight"]
    assert gate.sum() == pytest.approx(gate.numel() / 2, abs=1)
    assert torch.equal(gate, layouts["model.layers.1.mlp.up_proj.weight"])
    gate_history = seen[0::3]  # (gate, up, down) per update, three updates at steps 2, 4, 6
    assert len(gate_history) == 3
    for earlier, later in zip(gate_history, gate_history[1:]):
        assert not (later & ~earlier).any()  # a dropped block is never chosen again
    assert torch.equal(gate_history[-1], gate)
    # layer 0 was not in the gradual set and stays dense
    assert decoder_layers(model)[0].mlp.gate_proj.weight.ne(0).all()


@pytest.mark.parametrize("ce_weight, hidden_weight", [(0.0, 0.0), (0.5, 0.0), (0.0, 2.0)])
def test_distill_backward_gives_the_gradient_of_the_whole_batch_loss(ce_weight, hidden_weight):
    import copy

    import torch.nn.functional as F

    teacher = _tiny_qwen3()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(3)))
    x = _tokens(n=3)

    s_out = student(input_ids=x, output_hidden_states=True)
    t_out = teacher(input_ids=x, output_hidden_states=True)
    logits = s_out.logits
    ref = heal_mod.distillation_loss(logits, t_out.logits)
    if ce_weight:  # mean over the batch's predicted tokens, as the model's own loss is
        ref = ref + ce_weight * F.cross_entropy(logits[:, :-1].reshape(-1, 256), x[:, 1:].reshape(-1))
    if hidden_weight:
        assert len(s_out.hidden_states) == 3  # embeddings and two decoder layers
        rel = [((a.float() - b.float()).pow(2).sum() / b.float().pow(2).sum())
               for a, b in zip(s_out.hidden_states[1:], t_out.hidden_states[1:])]
        ref = ref + hidden_weight * sum(rel) / 2
    ref.backward()
    want = {n: p.grad.clone() for n, p in student.named_parameters() if p.grad is not None and ".layers." in n}
    student.zero_grad()

    got = heal_mod.distill_backward(student, teacher, x, 1.0, ce_weight, hidden_weight)
    assert got.item() == pytest.approx(ref.item(), rel=1e-5)
    for n, p in student.named_parameters():
        if n in want:
            torch.testing.assert_close(p.grad, want[n], rtol=1e-4, atol=1e-7)


def test_dropped_neuron_control_removes_whole_neuron_groups_and_survives_training():
    # The control: sort neurons by score, then keep or drop them in groups of one block.
    model = _tiny_qwen3()
    batches = [_tokens(), _tokens(n=2)]
    regroup_intermediate_neurons(model, batches, "wanda", BS, 0.5, layers={1}, order="score")
    prune_hf_mlps_sequential(model, batches, "wanda", BS, 0.5, shared=True, seed=0, layers={1},
                             selection="neurons")
    layouts = heal_mod.layouts_from_pruned_weights(model, BS, {1})
    gate = layouts["model.layers.1.mlp.gate_proj.weight"]
    down = layouts["model.layers.1.mlp.down_proj.weight"]
    kept_groups = gate.all(1)
    assert int(kept_groups.sum()) == gate.shape[0] // 2
    assert torch.equal(gate.any(1), kept_groups)             # a group is all kept or all dropped
    assert torch.equal(down.all(0), kept_groups) and torch.equal(down.any(0), kept_groups)
    assert torch.equal(gate, layouts["model.layers.1.mlp.up_proj.weight"])
    heal_mod.heal(model, _tokens(n=6), layouts, steps=2, lr=1e-3, batch_size=2, block_size=BS, warmup=1)
    mlp = decoder_layers(model)[1].mlp
    dead = (~kept_groups).repeat_interleave(BS)
    assert not mlp.gate_proj.weight[dead].any() and not mlp.down_proj.weight[:, dead].any()


def test_two_four_control_keeps_two_of_every_four_inputs_through_training():
    model = _tiny_qwen3()
    stats = collect_calibration_stats(model, [_tokens()], layers={1})
    masks = prune_two_four_in_place(model, stats, {1})
    assert set(masks) == {f"model.layers.1.mlp.{n}.weight" for n in ("gate_proj", "up_proj", "down_proj")}
    for mask in masks.values():
        assert bool((mask.view(mask.shape[0], -1, 4).sum(-1) == 2).all())
    # the two kept are the two highest |w| * norm of their four
    w0 = _tiny_qwen3()
    w = decoder_layers(w0)[1].mlp.gate_proj.weight.detach()
    score = (w.abs() * stats.act_norms[1]["mlp_in"][None, :]).view(w.shape[0], -1, 4)
    kept = masks["model.layers.1.mlp.gate_proj.weight"].view_as(score)
    assert bool((score.masked_fill(~kept, float("inf")).amin(-1)
                 >= score.masked_fill(kept, float("-inf")).amax(-1)).all())
    heal_mod.heal(model, _tokens(n=6), {}, steps=2, lr=1e-3, batch_size=2, block_size=BS, warmup=1,
                  element_masks=masks)
    params = dict(model.named_parameters())
    for name, mask in masks.items():
        assert not params[name][~mask].any()
        assert params[name][mask].ne(0).float().mean() > 0.99
    assert decoder_layers(model)[0].mlp.gate_proj.weight.ne(0).float().mean() > 0.99  # layer 0 untouched
