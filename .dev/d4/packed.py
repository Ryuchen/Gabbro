from bench import *


def header(kind):
    s = rd._QMV_HEADER
    idx = s.index("  } else if (BITS == 3)", s.index("inline float qdot_n"))
    if kind == "stock":
        return s
    lines = ["  } else if (BITS == 3 && FAST) {"]
    if kind == "bytes":
        lines += [
            "    const device ushort* u = (const device ushort*)w;",
            "    const ushort a=u[0], b=u[1], c=u[2];",
            "    const uchar bytes[6]={uchar(a),uchar(a>>8),uchar(b),uchar(b>>8),uchar(c),uchar(c>>8)};",
        ]
    else:
        lines += ["    const device ushort* u = (const device ushort*)w;"]
    for i in range(16):
        k = 3 * i
        denom = 1 << (k % 8)
        width = 8 if kind in ("bytes", "split") else 16
        left = min(3, width - k % width)
        for offset, n in [(k, left), (k + left, 3 - left)]:
            if not n:
                continue
            if kind == "bytes":
                val = f"bytes[{offset // 8}]"
            else:
                val = f"u[{offset // 16}]"
            shift = offset % (8 if kind == "bytes" else 16)
            mask = ((1 << n) - 1) << shift
            mul = (1 << (offset - k)) * denom / (1 << shift)
            if kind == "shift":
                expr = f"float(({val} >> {shift}) & {(1 << n) - 1})"
                mul = denom * (1 << (offset - k))
            else:
                expr = f"float({val} & {mask})"
            scale = "" if mul == 1 else f" * {float(mul)}f"
            lines.append(f"    accum += {expr} * (x_thread[{i}]{scale});")
    return s[:idx] + "\n".join(lines) + "\n" + s[idx:]


def build(b, kind):
    for fn in (
        rd._gate_up_window_kernel,
        rd._down_window_kernel,
        rd._gate_up_kernel,
        rd._down_kernel,
    ):
        fn.cache_clear()
    with patch.object(rd, "_QMV_HEADER", header(kind)):
        return rd._build_plan(b)


if __name__ == "__main__":
    b = setup()
    plans = {k: build(b, k) for k in ("stock", "bytes", "split", "half", "shift")}
    for m in (2, 3, 4, 1):
        xs = data(m)
        measure(
            ("gate", m),
            xs,
            {k: lambda a, p=p: gate(p, a) for k, p in plans.items()},
            16,
        )
        measure(
            ("down", m),
            xs,
            {k: lambda a, p=p: down(p, a) for k, p in plans.items()},
            16,
        )
