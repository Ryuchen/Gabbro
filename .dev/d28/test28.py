from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gaps28 import gaps
from qsa28 import dispatch, extension, mx


def test_overlap_commit():
    r = dict(
        first=1,
        end=10,
        spans=[(2, 4), (5, 8)],
        gpu=[(0, 2), (4, 6), (5, 7), (9, 9.5)],
        submit=[(0, 1), (3, 1), (1, 0), (8, 1)],
        metrics=dict(gpu_ms=5500, gpu_prefill_ms=1000),
    )
    assert gaps(r) == dict(
        uncovered_ms=4500,
        before_commit_ms=1000,
        queued_ms=3000,
        verify_gap_ms=3000,
        tail_ms=500,
        buffers=4,
        named_buffers=3,
        cycles=2,
    )


def test_guard():
    old = Mock()
    fast = SimpleNamespace(sparse_gqa_attention=old)

    def x(shape, dtype=mx.float16):
        return SimpleNamespace(shape=shape, dtype=dtype, ndim=len(shape))

    k = x((1, 2, 2048, 256))
    ids = x((1, 1, 1, 512), mx.uint32)
    with dispatch(fast, 72) as hits:
        for h, off, dtype, want in [
            (16, 2047, mx.float16, 72),
            (24, 2047, mx.float16, 64),
            (16, 2048, mx.float16, 64),
            (16, 2047, mx.bfloat16, 64),
        ]:
            fast.sparse_gqa_attention(
                x((1, h, 1, 256), dtype),
                k,
                k,
                ids,
                1.0,
                off,
                key_tile=64,
                dimension_tile=64,
            )
            assert old.call_args.kwargs["key_tile"] == want
    assert fast.sparse_gqa_attention is old and hits == [(1, 2047)]


@pytest.fixture(scope="module")
def fast():
    return extension()


@pytest.mark.parametrize("offset", [0, 59, 2043, 8191])
def test_tail(fast, offset):
    n = 9
    mx.random.seed(offset)
    q, k, v = [
        mx.random.normal((1, length, h, 256), dtype=mx.float16).transpose(0, 2, 1, 3)
        for h, length in [(16, n), (2, n + offset), (2, n + offset)]
    ]
    blocks = mx.broadcast_to(mx.arange(512, dtype=mx.uint32), (1, 1, n, 512))
    blocks = mx.contiguous(
        mx.where(blocks % 13 == 12, mx.array(4294967295, dtype=mx.uint32), blocks)
    )

    def run(tile):
        return fast.sparse_gqa_attention(
            q, k, v, blocks, 256**-0.5, offset, key_tile=tile, dimension_tile=64
        )

    a = run(65)
    b = run(72)
    assert mx.all(mx.isfinite(b)).item()
    assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
