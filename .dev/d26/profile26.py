import asyncio
import json
import os
from collections import Counter

from bench_resources import process_stats
from install23 import install
from micro23 import D, mx, use_extension

out = D / "results/d26"


async def main():
    fast = use_extension()
    from common20 import measure
    from engine import _run_single_test, ids, session
    from measure23 import Request, lib
    from strategy import depth_strategy

    lib.gpu_install()
    async with session(stock=True) as (e, _):
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        lm = e._adapter._language_model
        await measure(e, "novel_en", 0, 512, 16)
        with install(fast), depth_strategy(True):
            for depth in (1, 2):
                lm._omlx_mtp_depth = depth
                p = ids(e, 8192, "novel_en", 2)
                t = Request(e)
                lib.gpu_mark(depth)
                with process_stats() as metrics:
                    r = await _run_single_test(t, p, 32, len(p))
                lib.gpu_mark(0)
                mx.synchronize()
                path = out / f"detail{depth}.tsv"
                while n := lib.gpu_flush(os.fsencode(path)):
                    assert n > 0
                    await asyncio.sleep(0.01)
                counts = Counter()
                ms = Counter()
                for line in path.read_text().splitlines():
                    _, _, a, b, name = line.split("\t", 4)
                    if float(a) < t.first:
                        continue
                    counts[name] += 1
                    ms[name] += (float(b) - float(a)) * 1000
                print(
                    depth,
                    [(k[:78], counts[k], round(v, 1)) for k, v in ms.most_common(16)],
                )
                (out / f"profile{depth}.json").write_text(
                    json.dumps(
                        dict(metrics=metrics, counts=counts, ms=ms, ids=t.ids, stats=r)
                    )
                )
                path.unlink()


asyncio.run(main())
