import asyncio
import json
import sys
from contextlib import nullcontext

from common20 import D, measure, save
from engine import first, session
from gates import tiled

out = D / "results/d21"


async def run(mode):
    rows = map(json.loads, (D / "results/d20/long.jsonl").read_text().splitlines())
    prev = {
        r["profile"]: r["ids"]
        for r in rows
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }
    with (out / ("check-" + mode + ".jsonl")).open("x") as f:
        async with session(stock=True) as (e, _):
            layers = e._adapter._language_model.model.layers
            await measure(e, "code_python", 0, 1024, 12)
            for profile, j, steps in [
                ("novel_en", 2, [16384, 8192]),
                ("code_python", 1, [8192, 16384]),
            ]:
                for step in steps:
                    e._engine.engine.scheduler.config.prefill_step_size = step
                    with (
                        tiled(layers, mode) if step == 16384 else nullcontext([])
                    ) as hits:
                        r = await measure(e, profile, j, 16384, 32)
                    pos = first(prev[profile], r["ids"])
                    print(
                        profile,
                        step,
                        len(hits),
                        r["chunks"],
                        r["ttft_ms"],
                        r["processing_tps"],
                        pos,
                    )
                    save(f, dict(**r, mode=mode, step=step, hits=len(hits), first=pos))


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
