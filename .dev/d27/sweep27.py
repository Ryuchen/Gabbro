import asyncio
import os
import random
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bench_resources import coverage, intervals, process_stats
from micro23 import D, mx, use_extension


async def main():
    use_extension()
    from common20 import measure, save
    from engine import session
    from head27 import q, variant
    from measure23 import lib
    from moe26 import rd

    orig = q._plan
    raw = rd.routed_window
    rng = random.Random(27)
    lib.gpu_install()
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        head = lm.lm_head
        print("head", head.weight.shape, head.bits, head.group_size, head.scales.dtype)
        with (D / "results/d27/sweep.jsonl").open("x") as f:
            for m in (2, 3, 4):
                lm._omlx_mtp_depth = m - 1
                cases = []
                xs = []

                def capture(layer, x, rows, m=m, xs=xs):
                    if layer is head and rows == m and len(xs) < 4:
                        xs.append(x.reshape(m, -1))
                    return orig(layer, x, rows)

                def snap(p, x, ids, scores, m=m, cases=cases):
                    if x.shape[0] == m and len(cases) < 160:
                        cases.append((p, x, ids, scores))
                    return raw(p, x, ids, scores)

                with (
                    patch.object(rd, "routed_window", snap),
                    patch.object(q, "_plan", capture),
                ):
                    await measure(e, "novel_en", 2, 512, 44)
                print("captured", m, len(xs), len(cases))
                assert len(xs) == 4 and len(cases) == 160
                data = [cases[40 * j + i] for j in range(4) for i in (0, 13, 26, 39)]
                for _, *args in data:
                    mx.eval(args)
                await asyncio.get_running_loop().run_in_executor(
                    e._engine._mlx_executor, mx.eval, xs
                )
                plan = orig(head, xs[0], m)
                print("launch", plan.template, plan.grid)
                for target in ("head", "moe"):
                    if target == "head":
                        plans = {
                            k: variant(plan, k)
                            for k in ("base", "wide", "shift", "wide_2", "shift_2")
                        }

                        def play(k, plans=plans, xs=xs):
                            p = plans[k]
                            ys = [
                                p.kernel(
                                    inputs=[x, head.weight, head.scales, head.biases],
                                    template=p.template,
                                    grid=p.grid,
                                    threadgroup=(32, 2, 1),
                                    output_shapes=p.output_shapes,
                                    output_dtypes=p.output_dtypes,
                                )[0]
                                for x in xs
                            ]
                            mx.eval(ys)
                            return ys

                        count = len(xs)
                    else:
                        plans = {}
                        for k in [
                            "base",
                            "1x1",
                            "1x2",
                            "1x4",
                            "2x1",
                            "2x4",
                            "2x8",
                            "4x2",
                        ]:
                            a, b = (2, 2) if k == "base" else map(int, k.split("x"))

                            def remap(p, a=a, b=b):
                                w = p.gate_up_output[0] - 1
                                return p._replace(
                                    gate_up_grid=(32, b * (1 + w // (a * b)), 1),
                                    gate_up_template=[
                                        (t, {"RPS": a, "NSG": b}.get(t, v))
                                        for t, v in p.gate_up_template
                                    ],
                                )

                            plans[k] = (b, [(remap(p), *args) for p, *args in data])

                        def play(k, plans=plans):
                            b, inputs = plans[k]
                            with patch.object(rd, "_GATE_UP_SIMDGROUPS", b):
                                ys = [raw(*args) for _ in range(4) for args in inputs]
                            mx.eval(ys)
                            return ys

                        count = len(data) * 4
                    ref = mx.stack(play("base")).view(mx.uint16)
                    stats = {}
                    for k in plans:
                        y = mx.stack(play(k)).view(mx.uint16)
                        mismatch = mx.sum(y != ref).item()
                        stats[k] = dict(delta=mismatch, size=y.size, metrics=[])
                        if mismatch:
                            print("mismatch", m, k, mismatch)
                    order = list(plans)
                    for _ in range(11):
                        rng.shuffle(order)
                        for k in order:
                            if stats[k]["delta"]:
                                continue
                            lib.gpu_mark(1)
                            with process_stats() as metrics:
                                start = lib.gpu_now()
                                play(k)
                                end = lib.gpu_now()
                            lib.gpu_mark(0)
                            with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                                path = Path(tmp) / "gpu.tsv"
                                while pending := lib.gpu_flush(os.fsencode(path)):
                                    assert pending > 0
                                    await asyncio.sleep(0.001)
                                metrics["metal_us"] = (
                                    coverage(intervals(path), start, end) * 1000 / count
                                )
                            metrics["us"] = (end - start) * 1e6 / count
                            stats[k]["metrics"].append(metrics)
                    print(
                        target,
                        m,
                        {
                            k: round(median(r["us"] for r in st["metrics"]), 2)
                            for k, st in stats.items()
                            if not st["delta"]
                        },
                    )
                    save(f, dict(target=target, rows=m, count=count, stats=stats))


asyncio.run(main())
