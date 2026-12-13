"""Run in a fresh process, before any other attention extension is loaded."""

from types import SimpleNamespace

import pytest
from install23 import install
from micro23 import mx, use_extension


@pytest.fixture(scope="module")
def fast():
    return use_extension()


@pytest.mark.parametrize(
    "off,n",
    [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (61, 9),
        (2044, 9),
        (2048, 65),
        (4094, 127),
        (16380, 4),
        (32764, 4),
    ],
)
def test_boundaries(fast, off, n):
    mx.random.seed(off + n)
    q, k, v = [
        mx.random.normal((1, heads, rows, 256), dtype=mx.float16)
        for heads, rows in ((16, n), (2, off + n), (2, off + n))
    ]
    start = mx.maximum(0, (mx.arange(n) + off + 1) // 4 - 512)
    ids = (start[:, None] + mx.arange(512)[None, :]).astype(mx.uint32)[None, None]

    def call():
        return fast.sparse_gqa_attention(
            q, k, v, ids, 256**-0.5, off, key_tile=64, dimension_tile=64
        )

    old = fast.sparse_gqa_attention
    y = call()
    with install(fast) as hits:
        z = call()
    assert hits == [(n, off)] and fast.sparse_gqa_attention is old
    assert mx.array_equal(z.view(mx.uint8), y.view(mx.uint8)).item()
    assert mx.all(mx.isfinite(z)).item()


@pytest.mark.parametrize(
    "condition",
    ["off", "bf16", "wrong_heads", "wrong_tile", "other_chip", "indices", "cache"],
)
def test_fallback(condition, monkeypatch):
    def stub(*args, **kwargs):
        return kwargs["key_tile"]

    m = SimpleNamespace(sparse_gqa_attention=stub)
    if condition == "other_chip":
        monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "test"})
    dtype = mx.bfloat16 if condition == "bf16" else mx.float16
    q = mx.zeros((1, 24 if condition == "wrong_heads" else 16, 4, 256), dtype=dtype)
    k = mx.zeros((1, 2, 4, 256), dtype=dtype)
    idx = mx.zeros(
        (1, 1, 4, 512), dtype=mx.int32 if condition == "indices" else mx.uint32
    )
    tile = 128 if condition == "wrong_tile" else 64
    with install(m, condition != "off") as hits:
        assert (
            m.sparse_gqa_attention(
                q,
                k,
                k,
                idx,
                0.0625,
                int(condition == "cache"),
                key_tile=tile,
                dimension_tile=64,
            )
            == tile
        )
    assert not hits and m.sparse_gqa_attention is stub
