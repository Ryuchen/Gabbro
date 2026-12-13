"""Preserve the 32-leaf butterfly while varying the Metal row partition."""

import inspect
from functools import cache

import mlx.core as mx


def tree(k, n):
    if n == 1:
        return f"part[{k}]"
    return "(" + tree(k, n // 2) + "+" + tree(k + n // 2, n // 2) + ")"


@cache
def recurrence(lanes):
    assert lanes in (2, 4, 8, 16)
    from mlx_vlm.models.qwen3_5 import gated_delta as gd

    if lanes == 4:
        return gd._gated_delta_kernel_packed
    body = (
        inspect.getsource(gd._make_gated_delta_packed_kernel)
        .split('source = r"""')[1]
        .split('"""')[0]
    )
    assert "constexpr int lanes_per_row = 4;" in body
    body = body.replace(
        "constexpr int lanes_per_row = 4;", f"constexpr int lanes_per_row = {lanes};"
    )
    for var in ["kv_mem", "out"]:
        start = body.index("float " + var + " =")
        last = f"{var} += simd_shuffle_xor({var}, 2);"
        stop = body.index(last, start) + len(last)
        spec = f"float {var} = {tree(0, 32 // lanes)};\n"
        for stride in [1, 2, 4, 8]:
            if stride < lanes:
                spec += f"{var} += simd_shuffle_xor({var}, {stride});\n"
        body = body[:start] + spec + body[stop:]
    return mx.fast.metal_kernel(
        name="d29_delta_" + str(lanes),
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=body,
    )


def run(fn, lanes, groups, kw):
    return fn(**dict(kw, grid=(32, 4 * lanes, 32), threadgroup=(32, groups, 1)))
