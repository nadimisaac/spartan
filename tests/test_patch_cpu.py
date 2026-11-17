"""CPU spec for models/patch.py on a tiny randomly initialized Qwen3."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from spartan.models.patch import (  # noqa: E402
    collect_calibration_stats,
    decoder_layers,
    intermediate_permutation,
    mlp_param_audit,
    patch_mlps,
    prune_hf_mlps_in_place,
    prune_unstructured_wanda_in_place,
    regroup_intermediate_neurons,
    restore_mlp_weights,
    set_model_layouts,
    snapshot_mlp_weights,
    sparsify_model,
)

H, INTER, BS = 64, 96, 16


def _tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=H, intermediate_size=INTER, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, vocab_size=256, max_position_embeddings=64)
    return Qwen3ForCausalLM(cfg).eval()


def _tokens(n=3, t=16):
    return torch.randint(0, 256, (n, t), generator=torch.Generator().manual_seed(1))


def test_patch_at_zero_sparsity_matches_unpatched_before_and_after_sparsify():
    model = _tiny_qwen3()
    x = _tokens()
    with torch.no_grad():
        ref = model(input_ids=x).logits
    mlps = patch_mlps(model, "io_aware", block_size=BS, sparsity=0.0, seed=0, backend="torch")
    assert len(mlps) == 2 and type(decoder_layers(model)[0].mlp).__name__ == "SwiGLUMLP"
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=x).logits, ref, rtol=1e-4, atol=1e-4)
    assert sparsify_model(model) == 2
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=x).logits, ref, rtol=1e-4, atol=1e-4)
    audit = mlp_param_audit(model)
    assert audit["mlp_kept_fraction"] == 1.0 and audit["mlp_params"] == 2 * 3 * H * INTER


def test_patch_seeds_differ_per_layer_and_gate_up_shared():
    model = _tiny_qwen3()
    patch_mlps(model, "io_aware", block_size=BS, sparsity=0.5, seed=5, backend="torch")
    l0, l1 = (layer.mlp for layer in decoder_layers(model))
    assert torch.equal(l0.gate_proj.layout, l0.up_proj.layout)
    assert not torch.equal(l0.gate_proj.layout, l1.gate_proj.layout)
    assert l1.gate_proj.seed == 5 + 3 and l1.down_proj.seed == 5 + 3 + 2


def test_calibration_stats_shapes_and_grads():
    model = _tiny_qwen3()
    stats = collect_calibration_stats(model, [_tokens(), _tokens()], need_grads=True)
    assert stats.n_tokens == 2 * 3 * 16
    assert stats.act_norms[0]["mlp_in"].shape == (H,) and stats.act_norms[0]["down_in"].shape == (INTER,)
    assert stats.grads[1]["gate_proj"].shape == (INTER, H) and stats.grads[1]["down_proj"].shape == (H, INTER)
    assert all(p.grad is None for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())  # restored


@pytest.mark.parametrize("criterion", ["random", "magnitude", "wanda", "saliency"])
def test_prune_in_place_keeps_exact_fraction_and_restores(criterion):
    model = _tiny_qwen3()
    stats = collect_calibration_stats(model, [_tokens()], need_grads=(criterion == "saliency"))
    snap = snapshot_mlp_weights(model)
    info = prune_hf_mlps_in_place(model, criterion, BS, 0.5, shared=True, stats=stats, seed=0)
    assert info["kept_fraction"] == pytest.approx(0.5, abs=0.02)
    mlp = decoder_layers(model)[0].mlp
    # shared gate/up: identical zero pattern at block level
    gz = (mlp.gate_proj.weight.view(INTER // BS, BS, H // BS, BS).abs().sum((1, 3)) == 0)
    uz = (mlp.up_proj.weight.view(INTER // BS, BS, H // BS, BS).abs().sum((1, 3)) == 0)
    assert torch.equal(gz, uz) and gz.sum() == pytest.approx(gz.numel() / 2, abs=1)
    restore_mlp_weights(model, snap)
    for n, w in snap.items():
        assert torch.equal(dict(model.named_parameters())[n], w)


def test_unstructured_wanda_prunes_per_row():
    model = _tiny_qwen3()
    stats = collect_calibration_stats(model, [_tokens()])
    prune_unstructured_wanda_in_place(model, 0.25, stats)
    w = decoder_layers(model)[0].mlp.gate_proj.weight
    zeros_per_row = (w == 0).sum(1)
    assert torch.all(zeros_per_row == round(0.25 * H))


def test_set_model_layouts_then_sparsify_matches_in_place_pruning():
    model_a = _tiny_qwen3()
    model_b = _tiny_qwen3()  # same seed -> same weights
    x = _tokens()
    prune_hf_mlps_in_place(model_a, "magnitude", BS, 0.5, shared=True)
    patch_mlps(model_b, "io_aware", block_size=BS, sparsity=0.5, seed=0, backend="torch")
    set_model_layouts(model_b, "magnitude", BS, 0.5, shared=True)
    sparsify_model(model_b)
    assert decoder_layers(model_b)[0].mlp.gate_proj.layout_kind == "magnitude"
    with torch.no_grad():
        torch.testing.assert_close(model_b(input_ids=x).logits, model_a(input_ids=x).logits,
                                   rtol=1e-4, atol=1e-4)


def test_reconstruct_block_rows_refits_kept_blocks():
    """Refit lowers the output error vs plain masking and leaves dropped blocks at zero."""
    from spartan.layers.masks import layout_from_scores, layout_to_mask
    from spartan.models.patch import reconstruct_block_rows

    torch.manual_seed(0)
    bs, rows, k = 8, 32, 64
    basis = torch.randn(k, 16)
    x = torch.randn(4000, 16) @ basis.T + 0.1 * torch.randn(4000, k)  # correlated inputs
    w_dense = torch.randn(rows, k)
    layout = layout_from_scores(torch.rand(rows // bs, k // bs), 0.5, "row")
    mask = layout_to_mask(layout, bs)
    gram = x.T @ x

    w_masked = w_dense * mask
    w_refit = w_dense.clone()
    reconstruct_block_rows(w_refit, layout, gram, bs, damp=1e-6)

    target = x @ w_dense.T
    err_masked = (x @ w_masked.T - target).norm()
    err_refit = (x @ w_refit.T - target).norm()
    assert err_refit < 0.7 * err_masked
    assert torch.equal(w_refit[mask == 0], torch.zeros_like(w_refit[mask == 0]))

    # sparsity 0 with no damping: the refit is the identity
    full = torch.ones_like(layout)
    w_same = w_dense.clone()
    reconstruct_block_rows(w_same, full, gram, bs, damp=0.0)
    assert torch.allclose(w_same, w_dense, atol=5e-2)  # fp32 solve on an ill-conditioned Gram


def test_calibration_stats_layers_filter_restricts_hooks():
    model = _tiny_qwen3()
    stats = collect_calibration_stats(model, [_tokens()], need_grams=True, layers={1})
    assert set(stats.act_norms) == {1} and set(stats.grams) == {1}
    assert stats.grams[1]["mlp_in"].shape == (H, H) and stats.grams[1]["down_in"].shape == (INTER, INTER)


def test_sequential_prune_keeps_fraction_zeroes_dropped_blocks_and_runs():
    from spartan.models.patch import prune_hf_mlps_sequential

    model = _tiny_qwen3()
    batches = [_tokens(), _tokens(n=2)]
    info = prune_hf_mlps_sequential(model, batches, "wanda", BS, 0.5, shared=True, seed=0)
    assert info["kept_fraction"] == pytest.approx(0.5, abs=0.02)
    for layer in decoder_layers(model):
        for name in ("gate_proj", "up_proj", "down_proj"):
            w = getattr(layer.mlp, name).weight
            blocks = w.view(w.shape[0] // BS, BS, w.shape[1] // BS, BS).abs().sum((1, 3))
            assert (blocks == 0).sum() == pytest.approx(blocks.numel() / 2, abs=1)
            assert torch.isfinite(w).all()
    with torch.no_grad():
        out = model(input_ids=_tokens(), labels=_tokens())
    assert torch.isfinite(out.loss)


def test_sparsity_profile_keeps_the_budget_and_rejects_impossible_values():
    from spartan.models.patch import sparsity_profile

    layers = range(3, 11)
    prof = sparsity_profile(0.5, layers, depth_span=0.4, down_shift=0.2)
    assert prof[3] == pytest.approx((0.3 + 0.1, 0.3 - 0.2))
    assert prof[10] == pytest.approx((0.7 + 0.1, 0.7 - 0.2))
    # kept parameters: gate and up count twice, down once, same total as uniform 0.5
    kept = sum(2 * (1 - gu) + (1 - dn) for gu, dn in prof.values())
    assert kept == pytest.approx(3 * len(layers) * 0.5)
    assert sparsity_profile(0.5, [7]) == {7: (0.5, 0.5)}
    with pytest.raises(ValueError):
        sparsity_profile(0.9, layers, depth_span=0.4)
    with pytest.raises(ValueError):  # exactly 1.0 at the first layer deletes its MLP
        sparsity_profile(0.8, layers, depth_span=0.4)


def test_sequential_prune_honours_a_per_layer_profile():
    from spartan.models.patch import prune_hf_mlps_sequential, sparsity_profile

    model = _tiny_qwen3()
    prof = sparsity_profile(0.5, [0, 1], depth_span=0.5, down_shift=0.25)
    info = prune_hf_mlps_sequential(model, [_tokens()], "magnitude", BS, prof, shared=True, seed=0)
    assert info["kept_fraction"] == pytest.approx(0.5, abs=0.03)
    for i, layer in enumerate(decoder_layers(model)):
        for name, s in (("gate_proj", prof[i][0]), ("up_proj", prof[i][0]), ("down_proj", prof[i][1])):
            w = getattr(layer.mlp, name).weight
            blocks = w.view(w.shape[0] // BS, BS, w.shape[1] // BS, BS).abs().sum((1, 3))
            assert (blocks == 0).float().mean() == pytest.approx(s, abs=1.5 / blocks.numel()), (i, name)


def test_regrouping_intermediate_neurons_leaves_the_model_function_unchanged():
    model = _tiny_qwen3()
    x = _tokens()
    with torch.no_grad():
        ref = model(input_ids=x).logits
    before = decoder_layers(model)[1].mlp.gate_proj.weight.clone()
    info = regroup_intermediate_neurons(model, [x], "wanda", BS, 0.5, layers={1})
    after = decoder_layers(model)[1].mlp.gate_proj.weight
    assert not torch.equal(before, after)  # layer 1 was reordered
    assert set(info) == {1, "mean_before", "mean_after"}
    assert info[1]["retained_after"] >= info[1]["retained_before"]
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=x).logits, ref, rtol=1e-5, atol=1e-5)


def test_intermediate_permutation_recovers_a_planted_grouping():
    # 6 groups of 16 neurons; each group's weights live in its own hidden blocks, and half
    # the groups are 10x stronger. Shuffled, a 50% block layout keeps about half the score;
    # regrouped, it keeps nearly all of it.
    g = torch.Generator().manual_seed(0)
    gate = torch.zeros(INTER, H)
    down = torch.zeros(H, INTER)
    for grp in range(INTER // BS):
        rows = slice(grp * BS, (grp + 1) * BS)
        for c in (grp % 4, (grp + 1) % 4):
            cols = slice(c * BS, (c + 1) * BS)
            scale = 10.0 if grp % 2 == 0 else 1.0
            gate[rows, cols] = scale * (0.5 + torch.rand(BS, BS, generator=g))
            down[cols, rows] = scale * (0.5 + torch.rand(BS, BS, generator=g))
    shuffle = torch.randperm(INTER, generator=g)
    gate_s, down_s = gate[shuffle], down[:, shuffle]
    perm, info = intermediate_permutation(gate_s, gate_s.clone(), down_s, BS, 0.5)
    assert sorted(perm.tolist()) == list(range(INTER))
    assert info["retained_before"] < 0.8
    assert info["retained_after"] > 0.97
    # every new block that holds a strong neuron holds strong neurons of one hidden-block
    # pattern only (groups 0 and 4 share a pattern and may mix; the weak groups are dropped
    # whole at 50%, so their order does not change the score)
    origin = (shuffle[perm] // BS).view(-1, BS)
    strong = origin[(origin % 2 == 0).any(1)]
    assert strong.shape[0] == INTER // BS // 2
    assert bool((strong % 2 == 0).all()) and bool((strong % 4 == strong[:, :1] % 4).all())
