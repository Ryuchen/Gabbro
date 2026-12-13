"""One SIMD group per head, dispatch adjacent heads together for contiguous reads."""

from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

import mlx.core as mx

from omlx.patches import qwen35_gdn_prework as g


@cache
def kernels(key):
    pre, norm = g._qwen4_prefill_kernels() if key == "base" else (None, None)
    if key == "base":
        return pre, norm
    n = int(key[1:])
    assert n in (1, 2, 4, 8, 16)

    def remap(source):
        assert (
            "threadgroup_position_in_grid.z" in source
            and "threadgroup_position_in_grid.y" in source
        )
        if key[0] == "h":
            return source.replace(
                "threadgroup_position_in_grid.y", "thread_position_in_grid.z"
            ).replace("threadgroup_position_in_grid.z", "thread_position_in_grid.y")
        return source.replace(
            "threadgroup_position_in_grid.y", "thread_position_in_grid.y"
        )

    return (
        mx.fast.metal_kernel(
            name="d29_pre_" + key,
            input_names=["qkv", "conv_state", "conv_w", "q_scale", "k_scale", "s_len"],
            output_names=["q_out", "k_out", "v_out", "conv_out"],
            header=g._L2_SUM_HEADER,
            source=remap(g._qwen4_prefill_prework_source()),
        ),
        mx.fast.metal_kernel(
            name="d29_norm_" + key,
            input_names=["y", "z", "norm_w", "eps"],
            output_names=["out"],
            source=remap(g._qwen4_prefill_norm_gate_source()),
        ),
    )


def launch(func, key, kw):
    if key == "base":
        return func(**kw)
    args = kw.copy()
    _, rows, heads = args["grid"]
    if key[0] == "h":
        args["grid"] = (32, heads, rows)
    args["threadgroup"] = (32, int(key[1:]), 1)
    return func(**args)


@contextmanager
def install_gdn(a, b):
    original = g._qwen4_prefill_kernels()
    hits = [0, 0]

    def make(i, key):
        if key == "base":
            return original[i]
        func = kernels(key)[i]

        def call(**kw):
            if (
                kw["grid"][0] != 32
                or kw["grid"][2] != (64, 32)[i]
                or kw["inputs"][0].dtype != mx.float16
                or kw["grid"][1] > 65535
            ):
                return original[i](**kw)
            hits[i] += 1
            return launch(func, key, kw)

        return call

    with patch.object(
        g, "_qwen4_prefill_kernels", return_value=(make(0, a), make(1, b))
    ):
        yield hits
