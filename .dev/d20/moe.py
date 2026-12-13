from functools import cache
from unittest.mock import patch

import mlx.core as mx

from omlx.patches import qwen35_moe_routed_decode as rd


def planes(w, width, reverse=False):
    if width not in (8, 16, 32) or w.dtype != mx.uint32 or w.shape[-1] % 48:
        raise ValueError("Expected uint32 packed 512-weight tiles")
    dims = (3, width) if reverse else (width, 3)
    v = w.view(mx.uint16).reshape(-1, *dims).transpose(0, 2, 1)
    return mx.contiguous(v).reshape(-1).view(mx.uint32).reshape(w.shape)


@cache
def kernels(mode):
    old = rd._format_header
    original_name = rd._name

    def header(ns, fmt):
        s = old(ns, fmt)
        if ns not in ("rt", "rd"):
            return s
        assert fmt.word_loads
        if mode.startswith("p"):
            n = int(mode[1:])
            assert n in (8, 16, 32)
            before = "int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK"
            assert s.count(before) == 1
            s = s.replace(
                before, f"(int(simd_lid) / {n} * {3 * n} + int(simd_lid) % {n}) * 2"
            )
            for i in [1, 2]:
                s = s.replace(f"us[{i}] &", f"us[{n * i}] &")
        if mode == "scale":
            line = "    float sum = load_vector<T>(x, x_thread);"
            assert s.count(line) == 1
            advance = []
            for j in (3, 4, 8, 9, 14, 15):
                s = s.replace(f"(x[{j}] / 256.0f)", f"x[{j}]")
                advance.append(f"    x_thread[{j}] *= 0.00390625f;")
            s = s.replace(line, line + "\n" + "\n".join(advance))
        return s

    gate = rd._GATE_UP_WINDOW_HEAD
    down = rd._DOWN_WINDOW_HEAD
    if mode == "row":
        key = "int(threadgroup_position_in_grid.y)"
        blocks = "(1 + (NS + TOPK * NI) / ROWS)"
        gate = gate.replace(key + " % M", key + " / " + blocks).replace(
            key + " / M", key + " % " + blocks
        )
        down = down.replace("int(tid.y) % M", "int(tid.y) / (N / RPS)").replace(
            "int(tid.y) / M", "int(tid.y) % (N / RPS)"
        )
    q = rd._Format(3, 64, True, word_loads=True)
    s = rd._Format(8, 128, True)
    with (
        patch.object(rd, "_format_header", header),
        patch.object(rd, "_name", lambda f: "d20_" + mode + original_name(f)),
        patch.object(rd, "_GATE_UP_WINDOW_HEAD", gate),
        patch.object(rd, "_DOWN_WINDOW_HEAD", down),
    ):
        return rd._gate_up_window_kernel.__wrapped__(
            q, s, rd._Format(8, 64, True)
        ), rd._down_window_kernel.__wrapped__(q, s)


def convert(p, block, mode):
    if mode == "base":
        return p
    gate, down = kernels(mode)
    args = dict(window_gate_up_kernel=gate, window_down_kernel=down)
    if mode.startswith("p"):
        width = int(mode[1:])
        m = block.switch_mlp
        for lin, key in [
            (m.gate_up_proj, "gate_up_operands"),
            (m.down_proj, "down_operands"),
        ]:
            assert lin.bits == 3 and lin.group_size == 64
            w = lin.weight
            v = planes(w, width)
            mx.eval(v)
            assert (
                v.nbytes == w.nbytes
                and mx.array_equal(w, planes(v, width, True)).item()
            )
            args[key] = (rd._expert_view(v), *getattr(p, key)[1:])
    return p._replace(**args)
