"""Compare expert projection tiles on a fixed set of real prefill routes."""

import asyncio
import os
import random
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bench_resources import coverage, intervals, process_stats
from gemm31 import preload, tiles
from qsa28 import D, dispatch, extension, mx


async def main():
    preload()
    fast = extension()
    from common20 import measure, save
    from engine import session
    from measure23 import lib

    from omlx.patches import qwen35_moe_weighted_sum as mws

    lib.gpu_install()
    rng = random.Random(31)
    raw = mws._project_sorted
    async with session(stock=True) as (e, _):
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        cases = {2048: [], 512: []}
        calls = 0

        def grab(proj, x, idx, blocks):
            nonlocal calls
            if blocks is not None:
                if calls // 2 in (0, 13, 26, 39):
                    cases[proj.input_dims].append((proj, x, idx, blocks))
                calls += 1
            return raw(proj, x, idx, blocks)

        with patch.object(mws, "_project_sorted", grab), dispatch(fast, 72):
            await measure(e, "novel_en", 2, 8192, 4)
        print("projections", calls)
        assert calls == 80
        with (D / "results/d31/replay.jsonl").open("x") as f:
            for k, rows in cases.items():
                assert len(rows) == 4
                plans = []
                for p, x, idx, blocks in rows:
                    assert blocks[2] == 2
                    meta = {32: blocks[:2], 64: mws._build_mxfp4_blocks(idx, 256, 64)}
                    x = mx.contiguous(x)
                    mx.eval(x, idx, *meta.values())
                    plans.append((p, x, idx, meta))

                def run(v, plans=plans):
                    ys = [
                        raw(p, x, idx, (*meta[tiles[v]], v))
                        for p, x, idx, meta in plans
                    ]
                    mx.eval(ys)
                    return ys

                ref = run(2)
                order = list(tiles)
                for v in order:
                    got = run(v)
                    assert all(
                        mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
                        for a, b in zip(ref, got)
                    ), v
                print("bitwise", k, order)
                stats = {v: [] for v in order}
                for rep in range(5):
                    rng.shuffle(order)
                    for v in order:
                        lib.gpu_mark(1)
                        with process_stats() as m:
                            start = lib.gpu_now()
                            ys = run(v)
                            end = lib.gpu_now()
                        lib.gpu_mark(0)
                        with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                            path = Path(tmp) / "gpu.tsv"
                            while pending := lib.gpu_flush(os.fsencode(path)):
                                assert pending > 0
                                await asyncio.sleep(0.001)
                            m["metal_ms"] = coverage(intervals(path), start, end)
                        m["ms"] = (end - start) * 1000
                        stats[v].append(m)
                        del ys
                    print(
                        k,
                        rep,
                        {
                            v: round(median(t["ms"] for t in s) / 4, 2)
                            for v, s in stats.items()
                        },
                    )
                save(
                    f,
                    dict(
                        k=k,
                        routes=rows[0][2].size,
                        layers=[0, 13, 26, 39],
                        exact=True,
                        stats=stats,
                    ),
                )


asyncio.run(main())
