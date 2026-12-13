"""Reshape the GDN pipelined kernel actually selected by oMLX."""

from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

import mlx.core as mx

from omlx.custom_kernels.attention import gated_delta as gd


@cache
def pipeline(tb, db):
    assert gd._PIPE_DB == 16 and gd._PIPE_THREADS == 128 and gd._PIPE_TB == 12
    if (tb, db) == (12, 16):
        return gd._get_kernel_p()
    assert db in (8, 16, 32) and tb in (4, 8, 12, 16, 20, 24)
    source = gd._pipelined_source(tb)
    assert "constexpr int DB = 16;" in source and "constexpr int NT = 128;" in source
    source = source.replace(
        "constexpr int DB = 16;", f"constexpr int DB = {db};"
    ).replace("constexpr int NT = 128;", f"constexpr int NT = {db * 8};")
    return mx.fast.metal_kernel(
        name=f"d29_pipe_t{tb}_d{db}",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
        header=gd._HEADER,
    )


def run(fn, tb, db, kw):
    return fn(**dict(kw, grid=(1024, 32, 1), threadgroup=(8 * db, 1, 1)))


@contextmanager
def install_rec(key):
    if not key:
        yield []
        return
    tb, db = map(int, key.split("x"))
    orig = gd._get_kernel_p()
    fn = pipeline(tb, db)
    calls = []

    def wrapper(**kw):
        q, k, v, g, beta, state, t = kw["inputs"]
        if (
            q.shape == (1, t, 16, 128)
            and k.shape == q.shape
            and v.shape == (1, t, 32, 128)
            and q.dtype == mx.float16
            and t >= 256
            and state.dtype == mx.float32
        ):
            calls.append(t)
            return run(fn, tb, db, kw)
        return orig(**kw)

    with patch.object(gd, "_get_kernel_p", lambda: wrapper):
        yield calls
