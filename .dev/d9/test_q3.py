import mlx.core as mx
import pytest

from omlx._torch_stub import install

install()
from q3_layout import Plans, pack, rd, unpack  # noqa: E402


def test_roundtrip():
    mx.random.seed(123)
    for w in [
        mx.arange(48 * 3, dtype=mx.uint32).reshape(3, 48),
        mx.random.randint(0, 65536, (2, 4, 384), dtype=mx.uint32)
        .astype(mx.uint16)
        .view(mx.uint32),
    ]:
        assert mx.array_equal(unpack(pack(w)), w).item()
    for bad in [mx.zeros((32,), dtype=mx.uint32), mx.zeros((48,))]:
        with pytest.raises(ValueError):
            pack(bad)


def test_m1_projection():
    from tests.test_qwen35_moe_routed_decode import _block

    b = _block(2048, 512, top_k=8, experts=256, bits=3, dtype=mx.float16)
    p = rd._build_plan(b)
    plans = Plans()
    q = plans.get(b, p)
    assert q is plans.get(b, p) and plans.nbytes == 288 * 2**20
    for indices in [list(range(8)), list(range(248, 256)), [0, 255, 1, 1, 3, 7, 9, 24]]:
        ids = mx.array([indices, indices[::-1]], dtype=mx.uint32)
        x = mx.random.normal((2, 2048), dtype=mx.float16)
        scores = mx.softmax(mx.random.normal((2, 8), dtype=mx.float16), axis=-1)
        a, c = [rd.routed_window(plan, x, ids, scores) for plan in [p, q]]
        assert mx.array_equal(a.view(mx.uint8), c.view(mx.uint8)).item()
