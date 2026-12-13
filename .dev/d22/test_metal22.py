import mlx.core as mx
import pytest
from fast import fused
from install22 import eligible
from metal import deq, orig, run


@pytest.fixture(scope="module")
def tensors():
    mx.random.seed(123)
    x = mx.random.normal((1, 16384, 2048), dtype=mx.float16)
    qs = [
        mx.quantize(mx.random.normal((n, 2048), dtype=mx.float16) * 0.02, 64, 8)
        for n in (32, 32, 1)
    ]
    refs = [
        mx.concatenate([orig(x[:, :8192], q), orig(x[:, 8192:], q)], axis=1) for q in qs
    ]
    ab = mx.contiguous(mx.concatenate([deq(q) for q in qs[:2]], axis=0).T)
    return x, qs, refs, ab, deq(qs[2])


@pytest.mark.parametrize(
    "m", [1, 31, 32, 33, 4095, 8191, 8192, 8193, 12288, 16383, 16384]
)
def test_prefix(m, tensors):
    x, _, refs, ab, s = tensors
    v = x[:, :m]
    assert eligible(v) == (m > 8192)
    a, b = fused(v, ab, 4, 4)
    for y, ref in zip((a, b, run(v, s, 2, 1, 1)), refs):
        assert mx.array_equal(y.view(mx.uint16), ref[:, :m].view(mx.uint16)).item()


def test_detects_mlx_boundary(tensors):
    x, qs, refs, _, _ = tensors
    for q, ref in zip(qs, refs):
        assert not mx.array_equal(orig(x, q), ref).item()


def test_guard():
    assert not eligible(mx.zeros((1, 8193, 2048), dtype=mx.bfloat16))
    assert not eligible(mx.zeros((2, 8193, 2048), dtype=mx.float16))
    assert not eligible(mx.zeros((1, 8193, 1024), dtype=mx.float16))
    assert not eligible(mx.zeros((1, 16385, 2048), dtype=mx.float16))
