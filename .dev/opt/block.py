from qmv import variant, rd, mx, time, statistics
from unittest.mock import patch
from tests.test_qwen35_moe_routed_decode import _block

block = _block(2048, 512, bits=3, top_k=8, experts=256, dtype=mx.float16)
plans = {}
for name in ["stock", "vec", "half", "u16", "pair", "packed"]:
    for fn in (rd._gate_up_topk_kernel, rd._gate_up_kernel, rd._gate_up_window_kernel):
        fn.cache_clear()
    with patch.object(rd, "_QMV_HEADER", variant(rd._QMV_HEADER, name)):
        p = rd._build_plan(block)
    if name != "stock":
        p = p._replace(
            down_kernel=plans["stock"].down_kernel,
            window_down_kernel=plans["stock"].window_down_kernel,
        )
    plans[name] = p
for m in (1, 2, 3, 4):
    xs = [mx.random.normal((m, 2048)).astype(mx.float16) for i in range(32)]
    mx.eval(xs)

    def run(p):
        out = []
        for x in xs:
            logits = p.router_logits(x)
            if m == 1:
                y = rd.routed_decode_logits(p, x, logits)
            elif m < 4:
                y = rd.routed_window_logits(p, x, logits)
            else:
                y = rd.routed_window(p, x, *rd.softmax_topk_rows(logits, 8))
            out.append(y)
        mx.eval(out)
        return out

    ref = mx.stack(run(plans["stock"]))
    modes = list(plans)
    times = {k: [] for k in modes}
    for mode in modes:
        got = mx.stack(run(plans[mode]))
        assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(), (
            mode,
            m,
        )
    for rep in range(24):
        for mode in modes[rep % len(modes) :] + modes[: rep % len(modes)]:
            t = time.perf_counter()
            run(plans[mode])
            times[mode].append((time.perf_counter() - t) * 1e6 / len(xs))
    print("us", m, {k: round(statistics.median(v), 2) for k, v in times.items()})
