import asyncio
import json
import sys
import time
from contextlib import nullcontext

import mlx.core as mx
from common20 import D, measure, save
from engine import first, session
from fast import fused
from gates import tiled
from install22 import install, prepare
from metal import out, run


def setup(layers, repeat):
    start = time.perf_counter()
    packed = prepare(layers)
    elapsed = 1000 * (time.perf_counter() - start)
    x = mx.zeros((1, 16383, 2048), dtype=mx.float16)
    mx.eval(
        fused(x, next(iter(packed[0].values())), 4, 4),
        run(x, next(iter(packed[1].values())), 2, 1, 1),
    )
    print("prepack_ms", round(elapsed, 2))
    (out / ("setup-repeat.json" if repeat else "setup.json")).write_text(
        json.dumps(
            dict(
                prepack_ms=elapsed,
                nbytes=sum(x.nbytes for group in packed for x in group.values()),
            )
        )
    )
    return packed


async def main(repeat):
    rows = map(json.loads, (D / "results/d20/long.jsonl").read_text().splitlines())
    refs = {
        r["profile"]: r["ids"]
        for r in rows
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }
    with (out / ("repeat.jsonl" if repeat else "e2e.jsonl")).open("x") as f:
        async with session(stock=True) as (e, _):
            layers = e._adapter._language_model.model.layers
            packed = await asyncio.get_running_loop().run_in_executor(
                e._engine._mlx_executor, setup, layers, repeat
            )
            await measure(e, "code_python", 0, 1024, 12)
            schedule = (
                [("code_python", 1, ("tiled", "metal"))]
                if repeat
                else [
                    ("novel_en", 2, ("base", "tiled", "metal")),
                    ("code_python", 1, ("metal", "tiled", "base")),
                ]
            )
            for prof, j, order in schedule:
                for tag in order:
                    step = 8192 if tag == "base" else 16384
                    e._engine.engine.scheduler.config.prefill_step_size = step
                    ctx = {
                        "base": nullcontext([]),
                        "tiled": tiled(layers),
                        "metal": install(layers, packed),
                    }
                    with ctx[tag] as hits:
                        r = await measure(e, prof, j, 16384, 32)
                    assert len(hits) == dict(base=0, tiled=100, metal=70)[tag]
                    pos = first(refs[prof], r["ids"])
                    print(
                        prof,
                        tag,
                        len(hits),
                        r["chunks"],
                        r["ttft_ms"],
                        r["processing_tps"],
                        round(r["peak_memory_bytes"] / 2**30, 3),
                        pos,
                    )
                    save(f, dict(**r, mode=tag, step=step, hits=len(hits), first=pos))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] == ["repeat"]))
