"""CPU spec for what the paper's frozen run needs (docs/gpu-session-checklist.md, Session 3):
the dropped-neuron control, timing a recovery run's saved layouts, the trial column and
the exact Mann-Whitney test of scripts/significance.py, and the reduced-width rows of
scripts/mlp_budget.py. Everything runs on a tiny Qwen3 through the torch backend.
"""

import csv
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

from test_patch_cpu import BS, INTER, H, _tiny_qwen3, _tokens  # noqa: E402

from spartan.layers.masks import layout_to_mask  # noqa: E402
from spartan.models.patch import (  # noqa: E402
    LAYOUTS_FILE,
    PROJECTIONS,
    apply_timing_condition,
    decoder_layers,
    load_saved_layouts,
    mlp_param_audit,
    narrow_mlps_,
    patch_mlps_from_layouts,
    sparsify_model,
)
from spartan.training.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _script(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _logits(model):
    with torch.no_grad():
        return model(input_ids=_tokens()).logits


# ---------------------------------------------------------------------------------
# The dropped-neuron control
# ---------------------------------------------------------------------------------


def test_narrow_mlps_equals_zeroing_the_dropped_neurons():
    model, ref = _tiny_qwen3(), _tiny_qwen3()
    dense_params = mlp_param_audit(model)["mlp_params"]
    kept = narrow_mlps_(model, 0.5, group=BS, seed=3)
    assert sorted(kept) == [0, 1] and not torch.equal(kept[0], kept[1])  # per-layer choice
    width = INTER // 2
    for i, layer in enumerate(decoder_layers(model)):
        assert layer.mlp.gate_proj.weight.shape == (width, H)
        assert layer.mlp.up_proj.weight.shape == (width, H)
        assert layer.mlp.down_proj.weight.shape == (H, width)
        # whole groups of BS consecutive neurons are kept
        assert torch.equal(kept[i].view(-1, BS)[:, 0] % BS, torch.zeros(width // BS, dtype=torch.long))
        dropped = torch.ones(INTER, dtype=torch.bool)
        dropped[kept[i]] = False
        with torch.no_grad():
            decoder_layers(ref)[i].mlp.down_proj.weight[:, dropped] = 0
    torch.testing.assert_close(_logits(model), _logits(ref), rtol=1e-5, atol=1e-5)
    # the same share of MLP parameters as a 50% block layout removes
    assert mlp_param_audit(model)["mlp_params"] == dense_params // 2


def test_narrow_mlps_keeps_at_least_one_group_and_respects_layers():
    model = _tiny_qwen3()
    kept = narrow_mlps_(model, 0.99, group=BS, layers={1})
    assert list(kept) == [1] and kept[1].numel() == BS
    assert decoder_layers(model)[0].mlp.gate_proj.weight.shape == (INTER, H)
    with pytest.raises(ValueError, match="multiple"):
        narrow_mlps_(_tiny_qwen3(), 0.5, group=36)


# ---------------------------------------------------------------------------------
# Timing a recovery run's saved layouts
# ---------------------------------------------------------------------------------


def _saved_layouts(tmp_path, layer=1, model_name="tiny"):
    """A heal.py --save directory with layouts for one layer; gate/up shared, and one
    output block of down kept nowhere (the kernel must take an empty block-row)."""
    g = torch.Generator().manual_seed(0)
    gate = torch.rand((INTER // BS, H // BS), generator=g) < 0.5
    down = torch.rand((H // BS, INTER // BS), generator=g) < 0.4
    gate[0, 0] = down[0, 0] = True
    down[1] = False
    layouts = {f"model.layers.{layer}.mlp.gate_proj": gate,
               f"model.layers.{layer}.mlp.up_proj": gate.clone(),
               f"model.layers.{layer}.mlp.down_proj": down}
    # saved under the parameter names heal.py writes ("...down_proj.weight")
    torch.save({"layouts": {f"{k}.weight": v for k, v in layouts.items()}, "block_size": BS,
                "args": {"model": model_name, "sparsity": 0.5}}, tmp_path / LAYOUTS_FILE)
    return layouts


def test_saved_layouts_patch_only_their_layers_and_match_masked_weights(tmp_path):
    saved = _saved_layouts(tmp_path)
    layouts, bs = load_saved_layouts(tmp_path, model_name="tiny", block_size=BS)
    assert bs == BS and set(layouts) == set(saved)

    ref = _tiny_qwen3()
    with torch.no_grad():
        for name in PROJECTIONS:
            w = getattr(decoder_layers(ref)[1].mlp, name).weight
            w.mul_(layout_to_mask(saved[f"model.layers.1.mlp.{name}"].long(), BS).to(w.dtype))

    model = _tiny_qwen3()
    patched = patch_mlps_from_layouts(model, layouts, bs, "io_aware", backend="torch")
    assert len(patched) == 1
    l0, l1 = (layer.mlp for layer in decoder_layers(model))
    assert type(l0).__name__ != "SwiGLUMLP" and type(l1).__name__ == "SwiGLUMLP"  # layer 0 stays dense
    assert l1.shared_gate_up and l1.gate_proj.layout_kind == "custom"
    assert l1.down_proj.sparsity == pytest.approx(1 - saved["model.layers.1.mlp.down_proj"].float().mean().item())
    assert sparsify_model(model) == 1
    torch.testing.assert_close(_logits(model), _logits(ref), rtol=1e-4, atol=1e-4)

    # the checkpoint round trip train_timing.py does: a fresh model patched from the same file
    meta = dict(model_name="tiny", impl="io_aware", block_size=BS, structure="layouts:x")
    ckpt = save_checkpoint(tmp_path / "c.pt", model, meta)
    fresh = _tiny_qwen3()
    with torch.no_grad():
        for p in fresh.parameters():
            p.add_(1.0)  # so equality below can only come from the checkpoint
    apply_timing_condition(fresh, "io_aware", block_size=BS, layouts=layouts, backend="torch")
    load_checkpoint(ckpt, fresh, expect_meta=meta)
    torch.testing.assert_close(_logits(fresh), _logits(model), rtol=1e-5, atol=1e-5)


def test_saved_layouts_refuse_a_mismatch(tmp_path):
    _saved_layouts(tmp_path)
    with pytest.raises(ValueError, match="block size"):
        load_saved_layouts(tmp_path, block_size=2 * BS)
    with pytest.raises(ValueError, match="layouts are for"):
        load_saved_layouts(tmp_path, model_name="another")
    layouts, bs = load_saved_layouts(tmp_path)
    partial = {k: v for k, v in layouts.items() if "down_proj" not in k}
    with pytest.raises(ValueError, match="only"):
        patch_mlps_from_layouts(_tiny_qwen3(), partial, bs, backend="torch")
    extra = {**layouts, **{k.replace("layers.1", "layers.7"): v for k, v in layouts.items()}}
    with pytest.raises(ValueError, match="does not have"):
        patch_mlps_from_layouts(_tiny_qwen3(), extra, bs, backend="torch")
    torch.save({"layouts": {}, "block_size": BS, "args": {}}, tmp_path / LAYOUTS_FILE)
    with pytest.raises(ValueError, match="no layouts"):
        load_saved_layouts(tmp_path)


def test_apply_timing_condition_dispatch_and_refusals():
    model = _tiny_qwen3()
    ref = _logits(model)
    apply_timing_condition(model, "dense")
    torch.testing.assert_close(_logits(model), ref)
    apply_timing_condition(model, "dense", block_size=BS, sparsity=0.5, structure="neurons")
    assert decoder_layers(model)[0].mlp.gate_proj.weight.shape[0] == INTER // 2
    model = _tiny_qwen3()
    apply_timing_condition(model, "io_aware", block_size=BS, sparsity=0.5, backend="torch")
    assert sparsify_model(model) == 2
    with pytest.raises(ValueError, match="impl dense"):
        apply_timing_condition(_tiny_qwen3(), "io_aware", structure="neurons")
    with pytest.raises(ValueError, match="saved layouts"):
        apply_timing_condition(_tiny_qwen3(), "dense", layouts={"x": torch.ones(1, 1)})
    with pytest.raises(ValueError, match="structure"):
        apply_timing_condition(_tiny_qwen3(), "dense", structure="rows")


# ---------------------------------------------------------------------------------
# Trials and significance
# ---------------------------------------------------------------------------------


def test_mann_whitney_exact_values():
    sig = _script("significance")
    # complete separation of 5 against 5: U = 0 and the smallest possible p, 2 / C(10, 5)
    u, p = sig.mann_whitney_u([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert u == 0 and p == pytest.approx(2 / 252)
    u, p = sig.mann_whitney_u([6, 7, 8, 9, 10], [1, 2, 3, 4, 5])
    assert u == 25 and p == pytest.approx(2 / 252)
    assert sig.min_two_sided_p(5, 5) == pytest.approx(2 / 252)
    # 3 against 3, one inversion: rank sums 6 and 7 of 20 splits on each side, p = 4 / 20
    u, p = sig.mann_whitney_u([1, 2, 4], [3, 5, 6])
    assert u == 1 and p == pytest.approx(0.2)
    # identical samples: every pair is a tie, U is half the pairs, p = 1
    u, p = sig.mann_whitney_u([2.0, 2.0, 2.0], [2.0, 2.0, 2.0])
    assert u == 4.5 and p == 1.0
    assert sig.midranks([10, 20, 10, 30]) == [1.5, 3.0, 1.5, 4.0]
    with pytest.raises(ValueError):
        sig.mann_whitney_u([], [1.0])


def _step_row(impl, ms, trial, *, sparsity=0.0, block=64, structure="blocks", gpu="gpu-a"):
    return dict(model="Qwen/Qwen3-1.7B", impl=impl, kernel="v2" if impl == "io_aware" else "",
                criterion="random" if impl != "dense" else "", block_size=str(block),
                sparsity=str(sparsity), ms_per_step=str(ms), gpu=gpu, structure=structure, trial=str(trial))


def test_analyse_training_rows_groups_cells_and_tests_against_dense():
    sig = _script("significance")
    rows = [_step_row("dense", 300 + t, t) for t in range(5)]
    rows += [_step_row("io_aware", 250 + t, t, sparsity=0.8) for t in range(5)]
    rows += [_step_row("io_aware", 301.5, 0, sparsity=0.5, block=128)]
    rows += [_step_row("dense", 240 + t, t, sparsity=0.5, structure="neurons") for t in range(5)]
    rows += [_step_row("io_aware", 100, 0, sparsity=0.8, gpu="gpu-b")]  # no dense on that GPU
    table = {(r["gpu"], r["cell"]): r for r in sig.analyse(rows)}
    assert len(table) == 5
    dense = table[("gpu-a", "Qwen3-1.7B dense")]
    assert dense["n"] == 5 and dense["median"] == 302 and dense["p_two_sided"] == ""
    fast = table[("gpu-a", "Qwen3-1.7B io_aware v2 blocks sp0.8 b64")]
    assert fast["gain_pct"] == pytest.approx(100 * (1 - 252 / 302))
    assert fast["u"] == 0 and fast["p_two_sided"] == pytest.approx(2 / 252)
    single = table[("gpu-a", "Qwen3-1.7B io_aware v2 blocks sp0.5 b128")]
    assert single["n"] == 1 and single["p_two_sided"] == pytest.approx(1.0)  # one run proves nothing
    neurons = table[("gpu-a", "Qwen3-1.7B dense neurons sp0.5")]
    assert neurons["p_two_sided"] == pytest.approx(2 / 252)
    orphan = table[("gpu-b", "Qwen3-1.7B io_aware v2 blocks sp0.8 b64")]
    assert orphan["dense_n"] == 0 and orphan["gain_pct"] == ""


def test_analyse_decode_rows_split_by_batch_and_use_tokens_per_sec():
    sig = _script("significance")

    def row(impl, tps, trial, batch, sparsity=0.0):
        return dict(model="Qwen/Qwen3-8B", impl=impl, kernel="v2" if impl == "io_aware" else "",
                    block_size="64", sparsity=str(sparsity), batch_size=str(batch),
                    tokens_per_sec=str(tps), gpu="g", mode="cuda_graph", structure="blocks", trial=str(trial))

    rows = [row("dense", 100 + t, t, 1) for t in range(4)] + [row("dense", 1000, 0, 16)]
    rows += [row("io_aware", 120 + t, t, 1, 0.5) for t in range(4)] + [row("io_aware", 1100, 0, 16, 0.5)]
    rows += [dict(row("io_aware", "", 0, 1, 0.5))]  # a failed capture is skipped
    table = {r["cell"]: r for r in sig.analyse(rows)}
    b1 = table["Qwen3-8B batch1 cuda_graph io_aware v2 blocks sp0.5 b64"]
    assert b1["metric"] == "tokens_per_sec" and b1["n"] == 4
    assert b1["gain_pct"] == pytest.approx(100 * (121.5 / 101.5 - 1))
    assert b1["p_two_sided"] == pytest.approx(2 / math.comb(8, 4))
    b16 = table["Qwen3-8B batch16 cuda_graph io_aware v2 blocks sp0.5 b64"]
    assert b16["dense_median"] == 1000 and b16["gain_pct"] == pytest.approx(10.0)


def test_timing_csvs_carry_structure_and_trial(tmp_path):
    tt, db = _script("train_timing"), _script("decode_bench")
    assert tt.FIELDS[-2:] == ["structure", "trial"] and db.FIELDS[-2:] == ["structure", "trial"]
    assert tt.structure_label("neurons", "") == "neurons"
    assert tt.structure_label("blocks", "results/checkpoints/base_sp50") == "layouts:base_sp50"

    out = tmp_path / "step.csv"
    row = {k: 0 for k in tt.FIELDS}
    tt.append_row(out, {**row, "trial": 0}, tt.FIELDS)
    tt.append_row(out, {**row, "trial": 1}, tt.FIELDS)
    with out.open() as f:
        assert [r["trial"] for r in csv.DictReader(f)] == ["0", "1"]
    old = tmp_path / "old.csv"
    old.write_text(",".join(tt.FIELDS[:-2]) + "\n")
    with pytest.raises(SystemExit, match="different header"):
        tt.append_row(old, row, tt.FIELDS)

    # decode_bench upgrades a CSV written before the two columns existed
    legacy = tmp_path / "decode.csv"
    legacy.write_text(",".join(db.FIELDS[:-2]) + "\n" + ",".join(["x"] * (len(db.FIELDS) - 2)) + "\n")
    db.append_row(legacy, {k: 1 for k in db.FIELDS})
    with legacy.open() as f:
        rows = list(csv.DictReader(f))
    assert (rows[0]["structure"], rows[0]["trial"]) == ("blocks", "0") and rows[1]["trial"] == "1"


# ---------------------------------------------------------------------------------
# The reduced-width rows of the product budget
# ---------------------------------------------------------------------------------


def test_reduced_width_counts_whole_groups_like_the_model_control():
    mb = _script("mlp_budget")
    assert mb.reduced_width(6144, 0.5, 64) == 3072
    assert mb.reduced_width(6144, 0.8, 64) == 1216   # 19.2 groups of 64 -> 19
    assert mb.reduced_width(6144, 0.65, 64) == 2176  # 33.6 -> 34
    assert mb.reduced_width(384, 0.99, 16) == 16     # never zero
    kept = narrow_mlps_(_tiny_qwen3(), 0.8, group=BS)
    assert kept[0].numel() == mb.reduced_width(INTER, 0.8, BS)


def test_mlp_budget_reduced_width_rows(tmp_path, monkeypatch, capsys):
    mb = _script("mlp_budget")
    out = tmp_path / "budget.csv"
    monkeypatch.setattr(sys, "argv", [
        "mlp_budget.py", "--device", "cpu", "--backend", "torch", "--hidden", "64", "--inter", "96",
        "--m", "32", "--blocks", "16", "--repeats", "2", "--warmup", "1", "--sparsity", "0.5",
        "--reduced-width", "--out", str(out)])
    mb.main()
    with out.open() as f:
        rows = list(csv.DictReader(f))
    reduced = [r for r in rows if r["impl"] == "dense_reduced"]
    assert {r["component"] for r in reduced} == {c for c, _ in mb.PRODUCTS}
    assert all(r["inter"] == "48" and float(r["ms"]) > 0 and float(r["cublas_ms"]) > 0 for r in reduced)
    elem = [r for r in rows if r["impl"] == "elementwise_reduced"]
    assert {r["component"] for r in elem} == {"activation_forward", "activation_backward"}
    assert all(r["inter"] == "96" for r in rows if r["impl"] in ("cublas", "io_aware_v2", "elementwise"))
    assert "dense_reduced, intermediate width 48 of 96" in capsys.readouterr().out
