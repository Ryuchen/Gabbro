"""Private 3-bit QMV specializations for FP16 verification, K=2048 or 512."""

import re
from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

import mlx.core as mx

from omlx.patches import qwen35_moe_routed_decode as rd

q3 = rd._Format(3, 64, True, word_loads=True)
shared = rd._Format(8, 128, True)
gate = rd._Format(8, 64, True)
modes = [
    "base",
    "vec",
    "pre",
    "prevec",
    "prefloat",
    "zip",
    "zipvec",
    "zipfloat",
    "short",
]


def build(src, mode):
    assert mode in modes[1:]
    start = src.index("inline float qdot3_words(")
    end = src.index("template <typename T, int K, int NA, int NB>", start)
    head = src[:start]
    rows = src[end:]
    terms = re.findall(
        r"accum \+= half\(ushort\(us\[(\d)\] & (0x[a-f0-9]+)u\)\) \* (.*);",
        src[start:end],
    )
    assert len(terms) == 20
    # Keep both partial products for the four fields split at byte boundaries.
    # Shift the power-of-two adjustment to the activation register once per tile.
    values = []
    masks = []
    for word, mask, expr in terms:
        word = int(word)
        val = expr.replace("x[", "x_thread[")
        if mode == "short" and len(values) in (2, 15):
            mask = "0x01c0" if len(values) == 2 else "0x0380"
        if mode == "short" and mask in ("0x0100", "0x0300"):
            continue
        masks.append((word, mask))
        values.append(val)
    rows = (
        rows[: rows.index("  if (!FAST)")]
        + rows[rows.rindex("  for (int row = 0; row < NA + NB; row++)") :]
    )
    rows = rows.replace(
        "  constexpr int in_vec_size_w",
        "  static_assert(FAST && BITS==3 && GS==64 && K%BLOCK_SIZE==0);\n  constexpr int in_vec_size_w",
    )
    aa = rows.index("    for (int row", rows.index("float sum = load_vector"))
    bb = rows.index("    wa += BLOCK_SIZE", aa)
    base = rows[aa:bb]
    setup = base[base.index("      const bool") : base.index("      result[row]")]
    loop = "    for (int row=0; row<NA+NB; ++row){\n"
    pre = mode != "vec"
    text = ""
    if pre:
        text += "    float coeff[" + str(len(values)) + "];\n"
        for i, v in enumerate(values):
            text += f"    coeff[{i}]={v};\n"
    weight = "const device ushort *us=(const device ushort*)wl;"
    if "vec" in mode:
        weight = "const packed_ushort3 us=*((const device packed_ushort3*)wl);"
    zipped = mode.startswith("zip")
    if zipped:
        text += "    float dots[NA+NB]={0};\n"
    else:
        text += loop + setup + weight + "\n      float dot=0;\n"
    for j, ((word, mask), val) in enumerate(zip(masks, values)):
        factor = "float" if "float" in mode else "half"
        arg = f"coeff[{j}]" if pre else val
        stmt = f"{factor}(ushort(us[{word}] & {mask}u))*{arg};\n"
        if zipped:
            text += loop + setup + weight + "\n      dots[row]+=" + stmt + "    }\n"
        else:
            text += "      dot+=" + stmt
    if zipped:
        text += loop + setup + "      float dot=dots[row];\n"
    text += "      result[row]+=s*dot+sum*b;\n    }\n"
    return head + rows[:aa] + text + rows[bb:]


@cache
def kernels(mode):
    old = rd._format_header
    name = rd._name

    def fmt(ns, f):
        src = old(ns, f)
        return build(src, mode) if ns in ("rt", "rd") else src

    with (
        patch.object(rd, "_format_header", fmt),
        patch.object(rd, "_name", lambda x: "d30_" + mode + "_" + name(x)),
    ):
        return rd._gate_up_window_kernel.__wrapped__(
            q3, shared, gate
        ), rd._down_window_kernel.__wrapped__(q3, shared)


def convert(p, k):
    if k == "base":
        return p
    a, b = kernels(k)
    return p._replace(window_gate_up_kernel=a, window_down_kernel=b)


@contextmanager
def install_fused(enabled):
    counts = {}
    if not enabled:
        yield counts
        return
    assert mx.device_info()["device_name"] == "Apple M1 Max"
    original = rd.routed_window
    gu = rd._gate_up_window_kernel(q3, shared, gate)
    down = rd._down_window_kernel(q3, shared)
    plans = {}

    def wrapped(p, x, ids, scores):
        n = x.shape[0]
        if (
            n not in (2, 3, 4)
            or p.hidden != 2048
            or p.top_k != 8
            or p.dtype != mx.float16
            or p.gate_up_output != (4609,)
            or p.window_gate_up_kernel is not gu
            or p.window_down_kernel is not down
        ):
            return original(p, x, ids, scores)
        key = (id(p), n)
        if key not in plans:
            plans[key] = (p, convert(p, "prevec" if n == 4 else "vec"))
        counts[n] = counts.get(n, 0) + 1
        return original(plans[key][1], x, ids, scores)

    with patch.object(rd, "routed_window", wrapped):
        yield counts
