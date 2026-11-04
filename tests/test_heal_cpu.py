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
from spartan.models.patch import decoder_layers, prune_hf_mlps_sequential  # noqa: E402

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
