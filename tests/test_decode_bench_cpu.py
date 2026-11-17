"""CPU spec for the measurement helpers of scripts/decode_bench.py on a tiny Qwen3.

The real benchmark needs a GPU and the 1.7B model; here only the helpers are
exercised, on CPU, so a broken generate call, static-cache step or CSV row shows
up on the laptop. The CUDA-graph helpers must decline cleanly without CUDA.
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

from test_patch_cpu import BS, _tiny_qwen3  # noqa: E402

from spartan.models.patch import patch_mlps, sparsify_model  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "decode_bench", Path(__file__).resolve().parent.parent / "scripts" / "decode_bench.py")
decode_bench = importlib.util.module_from_spec(_spec)
sys.modules["decode_bench"] = decode_bench
_spec.loader.exec_module(decode_bench)

PROMPT, NEW = 16, 8  # the tiny config has max_position_embeddings=64
cuda_free = pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-CUDA fallback")


def _finite_positive(x) -> bool:
    return isinstance(x, float) and math.isfinite(x) and x > 0


def test_generate_tokens_per_sec_dense_cpu_returns_finite_positive_numbers():
    model = _tiny_qwen3()
    for batch in (1, 4):
        out = decode_bench.generate_tokens_per_sec(model, None, batch, PROMPT, NEW, warmup=1, repeats=2)
        assert set(out) == {"tokens_per_sec", "ms_per_token", "peak_mem_gb"}
        assert _finite_positive(out["tokens_per_sec"]) and _finite_positive(out["ms_per_token"])
        assert out["peak_mem_gb"] == 0.0  # no CUDA on the laptop
        # tokens_per_sec and ms_per_token are the same measurement from two sides.
        assert out["tokens_per_sec"] == pytest.approx(batch * 1000.0 / out["ms_per_token"], rel=1e-6)


def test_time_mlp_call_dense_and_torch_backend_sparse():
    model = _tiny_qwen3()
    dense_ms = decode_bench.time_mlp_call(model.model.layers[0].mlp, 4, warmup=1, repeats=3)
    assert _finite_positive(dense_ms)
    patch_mlps(model, "io_aware", block_size=BS, sparsity=0.5, seed=0, backend="torch")
    sparsify_model(model)
    sparse_ms = decode_bench.time_mlp_call(model.model.layers[0].mlp, 4, warmup=1, repeats=3)
    assert _finite_positive(sparse_ms)


def test_static_decoder_eager_step_matches_full_forward_and_generate():
    """The captured step's body, run eagerly: every step's logits equal a no-cache forward
    over the same prefix (teacher-forced on its own tokens), and the greedy tokens equal
    HF generate's. Prefill twice to prove the cache reset is a real reset."""
    model = _tiny_qwen3()
    batch = 3
    inputs = decode_bench.make_prompt(None, batch, PROMPT, "cpu", vocab_size=model.config.vocab_size)
    dec = decode_bench.StaticDecoder(model, batch, PROMPT, NEW)
    assert dec.static_mask.dtype == torch.bool and dec.static_mask.shape == (batch, 1, 1, PROMPT + NEW)

    dec.prefill(inputs["input_ids"])
    dec.decode(2)  # dirty the cache, then start over
    dec.prefill(inputs["input_ids"])
    step_logits = []

    def recording_step():
        logits = dec.step_forward()
        step_logits.append(logits[:, 0].clone())
        return logits

    tokens = dec.decode(NEW, recording_step)
    assert tokens.shape == (batch, NEW) and dec.pos == PROMPT + NEW
    assert bool(dec.static_mask[..., :PROMPT + NEW].all())

    with torch.no_grad():
        full = model(input_ids=torch.cat([inputs["input_ids"], tokens], dim=1)).logits
    for i, logits in enumerate(step_logits):
        torch.testing.assert_close(logits, full[:, PROMPT + i], rtol=1e-4, atol=1e-4)
    eager = decode_bench.eager_greedy_tokens(model, None, inputs, NEW)
    assert torch.equal(tokens, eager)


@cuda_free
def test_graph_helpers_decline_cleanly_without_cuda():
    model = _tiny_qwen3()
    out = decode_bench.graph_tokens_per_sec(model, None, 2, PROMPT, NEW, warmup=1, repeats=1)
    assert out["tokens_per_sec"] is None and out["ms_per_token"] is None
    assert out["tokens_match"] is None and "CUDA" in out["error"]
    assert decode_bench.time_mlp_call_graph(model.model.layers[0].mlp, 2) is None


def test_make_prompt_shapes_and_csv_append_upgrades_old_header(tmp_path):
    inputs = decode_bench.make_prompt(None, 3, PROMPT, "cpu", vocab_size=256)
    assert inputs["input_ids"].shape == (3, PROMPT) and inputs["input_ids"].max() < 256
    assert torch.equal(inputs["input_ids"][0], inputs["input_ids"][2])  # identical rows
    assert inputs["attention_mask"].shape == (3, PROMPT) and bool(inputs["attention_mask"].all())

    fields = decode_bench.FIELDS
    assert fields[:3] == ["model", "impl", "kernel"]
    assert fields[-4:] == ["mode", "mlp_ms_per_call_graph", "structure", "trial"]
    old_fields = fields[:-4]  # the header the first H100 run wrote
    out = tmp_path / "decode.csv"
    out.write_text(",".join(old_fields) + "\n" + ",".join(["x"] * len(old_fields)) + "\n")

    row = {k: 0 for k in fields}
    row.update(mode="cuda_graph", tokens_per_sec=None, mlp_ms_per_call_graph=None)
    decode_bench.append_row(out, row)
    lines = out.read_text().splitlines()
    assert lines[0] == ",".join(fields) and len(lines) == 3
    old, new = lines[1].split(","), lines[2].split(",")
    assert old[-4:] == ["eager", "", "blocks", "0"] and old[:-4] == ["x"] * len(old_fields)
    assert new[fields.index("mode")] == "cuda_graph" and new[fields.index("tokens_per_sec")] == ""

    # a CSV from before the structure and trial columns (the 2026-11-12 header) upgrades too
    mid_fields = fields[:-2]
    out.write_text(",".join(mid_fields) + "\n" + ",".join(["x"] * len(mid_fields)) + "\n")
    decode_bench.append_row(out, row)
    lines = out.read_text().splitlines()
    assert lines[0] == ",".join(fields) and lines[1].split(",")[-2:] == ["blocks", "0"]

    out.write_text("model,nonsense\n")
    with pytest.raises(ValueError):
        decode_bench.append_row(out, row)
