import asyncio
import random
from statistics import median
from unittest.mock import patch

from bench_resources import process_stats
from micro23 import D, mx, use_extension


async def main():
    use_extension()
    import os
    import tempfile
    from pathlib import Path

    from bench_resources import coverage, intervals
    from common20 import measure, save
    from engine import session
    from measure23 import lib
    from moe26 import convert, rd

    raw = rd.routed_window
    modes = [
        "base",
        "early",
        "weight",
        "lanes",
        "early_weight",
        "early_lanes",
        "early_weight_lanes",
    ]
    lib.gpu_install()
    rng = random.Random(26)
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        with (D / "results/d26/replay.jsonl").open("x") as f:
            for m in (2, 3, 4):
                lm._omlx_mtp_depth = m - 1
                cases = []

                def snap(p, x, ids, scores, m=m, cases=cases):
                    if x.shape[0] == m and len(cases) < 40 * 4:
                        cases.append((p, x, ids, scores))
                    return raw(p, x, ids, scores)

                with patch.object(rd, "routed_window", snap):
                    await measure(e, "novel_en", 2, 512, 36)
                print("captured", m, len(cases))
                assert len(cases) == 160
                data = [cases[j * 40 + i] for j in range(4) for i in (0, 13, 26, 39)]
                for _p, *args in data:
                    mx.eval(args)
                plans = {
                    k: [(convert(p, k), *args) for p, *args in data] for k in modes
                }

                def play(k, n=1, plans=plans):
                    y = [raw(*args) for _ in range(n) for args in plans[k]]
                    mx.eval(y)
                    return y

                ref = mx.stack(play("base")).view(mx.uint16)
                stats = {}
                for k in modes:
                    delta = mx.sum(mx.stack(play(k)).view(mx.uint16) != ref).item()
                    stats[k] = dict(mismatch=delta, size=ref.size, measurements=[])
                print(
                    "delta",
                    [(k, v["mismatch"]) for k, v in stats.items() if v["mismatch"]],
                )
                for _ in range(11):
                    rng.shuffle(modes)
                    for k in modes:
                        if stats[k]["mismatch"]:
                            continue
                        lib.gpu_mark(1)
                        with process_stats() as metrics:
                            start = lib.gpu_now()
                            play(k, 5)
                            end = lib.gpu_now()
                        lib.gpu_mark(0)
                        with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                            path = Path(tmp) / "gpu.tsv"
                            while pending := lib.gpu_flush(os.fsencode(path)):
                                assert pending > 0
                                await asyncio.sleep(0.001)
                            metrics["metal_ms"] = coverage(intervals(path), start, end)
                        metrics["us"] = (end - start) * 1e6 / (len(data) * 5)
                        stats[k]["measurements"].append(metrics)
                print(
                    m,
                    {
                        k: round(median(t["us"] for t in s["measurements"]), 2)
                        for k, s in stats.items()
                        if s["measurements"]
                    },
                )
                save(f, dict(rows=m, stats=stats))


asyncio.run(main())
