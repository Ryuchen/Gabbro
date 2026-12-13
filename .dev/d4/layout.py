from bench import *


def rearrange(k):
    s = rd._GATE_UP_ROUTED
    if k == 128:
        return s
    return f"""
    constexpr int stride = {k};
    const int slot = (b / stride) % TOPK;
    const int tile = (b / (stride * TOPK)) * stride + b % stride;
    const int out_row = tile * ROWS + int(simd_gid) * RPS;
""" + s[s.index("    const size_t expert") :]


def fused():
    s = rd._GATE_UP_ROUTED
    i = s.index("    rt::qmv_rows")
    body = s[i:]
    return (
        s[:i]
        + """
    int other=-1;
    for(int j=0;j<TOPK;j++) {
        if (rhs_row[(window_row==0 ? TOPK : -TOPK)+j]==expert) other=j;
    }
    if(window_row==1 && other>=0) return;
"""
        + body
        + """
    if(other>=0) {
      const auto x=x_row+K;
      const auto y=y_row+(TOPK*NI+NS+1);
      const int slot=other;
"""
        + body
        + "    }\n"
    )


def make(b, k):
    rd._gate_up_window_kernel.cache_clear()
    with patch.object(rd, "_GATE_UP_ROUTED", fused() if k == "pair" else rearrange(k)):
        return rd._build_plan(b)


def samples(n, m, count=32):
    xs = data(m, count)
    for idx, (x, h, i, s) in enumerate(xs):
        a = random.sample(range(256), 8 * m)
        ids = [a[:8]]
        for j in range(1, m):
            row = random.sample(ids[0], n) + a[j * 8 : j * 8 + 8 - n]
            random.shuffle(row)
            ids.append(row)
        xs[idx] = (x, h, mx.array(ids, dtype=mx.uint32), s)
    mx.eval(xs)
    return xs


if __name__ == "__main__":
    random.seed(1)
    block = setup()
    plans = {k: make(block, k) for k in (128, 1, 4, 16, 32, "pair")}
    for m, n in [(2, 3), (2, 4), (2, 8), (2, 0), (3, 3), (4, 4)]:
        xs = samples(n, m)
        measure(
            ("layout", m, n),
            xs,
            {
                k: lambda a, p=p: gate(p, a)
                for k, p in plans.items()
                if m == 2 or k != "pair"
            },
            18,
        )
