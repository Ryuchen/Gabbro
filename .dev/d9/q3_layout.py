"""Lossless 32+16 bit storage for groups of 32 lanes of 16 affine 3-bit weights."""

import time
from functools import cache
from unittest.mock import patch

import mlx.core as mx

from omlx.patches import qwen35_moe_routed_decode as rd


def pack(weight):
    if weight.dtype != mx.uint32 or weight.shape[-1] % 48:
        raise ValueError("Expected complete 512-weight tiles")
    src = weight.view(mx.uint16).reshape(-1, 32, 3)
    lo = src[:, :, :2].reshape(-1, 64)
    hi = src[:, :, 2]
    return (
        mx.contiguous(mx.concatenate([lo, hi], axis=1))
        .view(mx.uint32)
        .reshape(weight.shape)
    )


def unpack(weight):
    src = weight.view(mx.uint16).reshape(-1, 96)
    out = mx.concatenate(
        [src[:, :64].reshape(-1, 32, 2), src[:, 64:].reshape(-1, 32, 1)], axis=-1
    )
    return mx.contiguous(out.reshape(-1, 96)).view(mx.uint32).reshape(weight.shape)


@cache
def kernels():
    header = rd._format_header
    name = rd._name

    def layout(ns, fmt):
        src = header(ns, fmt)
        if ns not in ("rt", "rd"):
            return src
        assert fmt.word_loads and fmt.bits == 3 and fmt.group_size == 64 and fmt.fast
        src = src.replace(
            "qdot3_words(wl, x_thread, s, b, sum)",
            "qdot3_words(wl, x_thread, s, b, sum, simd_lid)",
        )
        old = "  const device ushort* us = (const device ushort*)w;"
        assert src.count(old) == 1
        a = src.index("inline float qdot3_words(")
        b = src.index(old, a)
        signature = src[a:b].replace("float sum) {", "float sum, uint lane) {")
        src = src[:a] + signature + src[b:]
        src = src.replace(
            old,
            """
  const uint low = ((const device uint*)w)[lane];
  const ushort us[3] = {ushort(low), ushort(low >> 16),
                        ((const device ushort*)w)[64 + lane]};""",
        )
        return src.replace(
            "const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;",
            "const int lane_w = 0;",
        )

    q3 = rd._Format(3, 64, True, word_loads=True)
    shared = rd._Format(8, 128, True)
    with (
        patch.object(rd, "_format_header", layout),
        patch.object(rd, "_name", lambda fmt: "m1_split_" + name(fmt)),
    ):
        gate = rd._gate_up_window_kernel.__wrapped__(
            q3, shared, rd._Format(8, 64, True)
        )
        down = rd._down_window_kernel.__wrapped__(q3, shared)
    return gate, down


class Plans:
    def __init__(self):
        self.items = {}
        self.nbytes = 0
        self.seconds = 0

    def get(self, block, plan):
        key = id(block)
        if key in self.items:
            return self.items[key]
        start = time.perf_counter()
        gate, down = kernels()

        def convert(linear, operands):
            assert (
                linear.bits == 3 and linear.group_size == 64 and linear.mode == "affine"
            )
            weight = linear.weight
            assert weight.shape[0] == 256 and weight.shape[-1] in (48, 192)
            packed = pack(weight)
            mx.eval(packed)
            assert (
                packed.nbytes == weight.nbytes
                and mx.array_equal(unpack(packed), weight).item()
            )
            self.nbytes += packed.nbytes
            return (rd._expert_view(packed), *operands[1:])

        m = block.switch_mlp
        alt = plan._replace(
            window_gate_up_kernel=gate,
            window_down_kernel=down,
            gate_up_operands=convert(m.gate_up_proj, plan.gate_up_operands),
            down_operands=convert(m.down_proj, plan.down_operands),
        )
        self.items[key] = alt
        self.seconds += time.perf_counter() - start
        return alt
