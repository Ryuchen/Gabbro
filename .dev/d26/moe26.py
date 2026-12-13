from functools import cache
from unittest.mock import patch

from omlx.patches import qwen35_moe_routed_decode as rd


def transform(mode):
    common = rd._COMMON
    gate = rd._GATE_UP_SHARED
    down = rd._DOWN_TAIL
    if "lanes" in mode:
        common = common.replace(
            "if (simd_lid == 0) {\n    for (int row = 0; row < RPS; row++) {",
            "if (int(simd_lid) < RPS) {\n    { const int row = int(simd_lid);",
        )
    if "early" in mode:
        gate = gate.replace(
            "= static_cast<T>(result[0]);",
            "= omlx_mlx_sigmoid<T>(static_cast<T>(result[0]));",
        )
        down = (
            down[: down.index("      T sg;")]
            + "      const T sg = GATE_VALUE;\n"
            + down[down.index("      const T sh =") :]
        )
    if "weight" in mode:
        down = down.replace(
            "part[slot * RPS + row] = static_cast<T>(result[row]);",
            """const T z = static_cast<T>(result[row]);
        part[slot * RPS + row] = slot == TOPK ? z : T(float(z) * float(scores[slot]));""",
        )
        down = down.replace(
            "T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]))",
            "part[j * RPS + int(simd_lid)]",
        )
    return common, gate, down


@cache
def kernels(mode):
    common, gate, down = transform(mode)
    name = rd._name
    q = rd._Format(3, 64, True, word_loads=True)
    s = rd._Format(8, 128, True)
    with (
        patch.object(rd, "_COMMON", common),
        patch.object(rd, "_GATE_UP_SHARED", gate),
        patch.object(rd, "_DOWN_TAIL", down),
        patch.object(rd, "_name", lambda f: "d26_" + mode + name(f)),
    ):
        return rd._gate_up_window_kernel.__wrapped__(
            q, s, rd._Format(8, 64, True)
        ), rd._down_window_kernel.__wrapped__(q, s)


def convert(p, mode):
    if mode == "base":
        return p
    gate, down = kernels(mode)
    return p._replace(window_gate_up_kernel=gate, window_down_kernel=down)
