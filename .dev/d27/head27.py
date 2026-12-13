from copy import copy
from functools import cache

from omlx.patches import row_exact_qmv as q


@cache
def wide(mode):
    source = q._header(6, 64, True, True)
    start = source.index("inline void decode_w(")
    end = source.index("// Tiny scale/bias", start)
    loads = ["const device ushort* u = (const device ushort*)w;"]
    dots = ["float acc=0;"]
    for i, mask in enumerate([0x3F, 0xC0, 15, 0xF0, 3, 0xFC] * 2):
        hi = i // 2 % 2
        scale = 256 if i % 6 in (2, 4) else 1
        word = f"(u[{i // 4}] & {mask << (8 * hi)}u)"
        if mode == "shift" and hi:
            word = f"({word} >> 8)"
        if mode == "wide" and hi:
            scale /= 256
        loads.append(f"wq[{i}]=half(ushort({word}));")
        idx = i // 6 * 4 + [0, 1, 1, 2, 2, 3][i % 6]
        dots.append(f"acc+=wq[{i}]*(x[{idx}]*{float(scale)}f);")
    h = (
        source[:start]
        + "inline void decode_w(const device uint8_t* w, thread float* wq){\n"
        + "\n".join(loads)
        + "\n}\ninline float wdot(const thread float* wq,const thread float* x){\n"
        + "\n".join(dots)
        + "\nreturn acc;\n}\n"
        + source[end:]
    )
    return q.live_rows.kernel(
        row=q._TILE_ROW,
        rows=q._launch_rows,
        name="d27_q6_" + mode,
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=h,
        source=q._SOURCE,
    )


def variant(plan, mode):
    if mode == "base":
        return plan
    p = copy(plan)
    p.kernel = wide(mode.split("_")[0])
    if mode.endswith("_2"):
        p.template = [(k, 2 if k == "RPS" else v) for k, v in p.template]
        p.grid = (*p.grid[:2], p.grid[2] * 2)
    return p
