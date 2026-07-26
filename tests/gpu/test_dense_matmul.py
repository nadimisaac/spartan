"""Correctness of the vendored dense Triton matmul against cuBLAS."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("shape", [(128, 300, 96), (100, 96, 130), (256, 2048, 6144)])
def test_matches_cublas_fp16(shape):
    from spartan.kernels.dense_matmul import matmul

    M, K, N = shape
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    out = matmul(a, b)
    ref = (a.float() @ b.float())
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
