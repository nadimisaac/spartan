"""CPU spec for the measurement helpers of scripts/decode_bench.py on a tiny Qwen3.

The real benchmark needs a GPU and the 1.7B model; here only the helpers are
exercised, on CPU, so a broken generate call or CSV row shows up on the laptop.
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


def test_make_prompt_shapes_and_csv_row_fields(tmp_path):
    inputs = decode_bench.make_prompt(None, 3, PROMPT, "cpu", vocab_size=256)
    assert inputs["input_ids"].shape == (3, PROMPT) and inputs["input_ids"].max() < 256
    assert torch.equal(inputs["input_ids"][0], inputs["input_ids"][2])  # identical rows
    assert inputs["attention_mask"].shape == (3, PROMPT) and bool(inputs["attention_mask"].all())

    row = {k: 0 for k in decode_bench.FIELDS}
    out = tmp_path / "decode.csv"
    decode_bench.append_row(out, row)
    decode_bench.append_row(out, row)
    lines = out.read_text().splitlines()
    assert lines[0] == ",".join(decode_bench.FIELDS) and len(lines) == 3
    assert decode_bench.FIELDS[:3] == ["model", "impl", "kernel"] and "mlp_ms_per_call" in decode_bench.FIELDS
