import argparse
import asyncio
import json

from common20 import D, measure, out, save
from control import mode_context
from engine import first, session
from moe import rd


async def run(split):
    refs = {
        (r["profile"], r["trial"]): r["ids"]
        for r in map(
            json.loads, (D / "results/d19/serial.jsonl").read_text().splitlines()
        )
    }
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        lm._omlx_mtp_depth = 2
        lm._omlx_mtp_depth_fixed = False
        filename = "split.jsonl" if split else "confirm.jsonl"
        with (out / filename).open("x") as f:
            for j in range(4):
                for prof in ["novel_en", "code_python"] if j else ["code_python"]:
                    modes = (
                        ["both", "batch", "base", "paired"]
                        if split
                        else ["base", "both", "row"]
                    )
                    for mode in modes[j:] + modes[:j]:
                        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                            del e._adapter._omlx_mtp_depth_seed
                        with mode_context(mode):
                            r = await measure(e, prof, j, 512, 128 if j else 32)
                        pos = first(r["ids"], refs[prof, j]) if j else None
                        print(j, prof, mode, r["gen_tps"], pos)
                        save(f, dict(**r, mode=mode, first=pos))
                        assert not rd._WINDOW_DISABLED
        if split:
            return
        lm._omlx_mtp_depth = 1
        lm._omlx_mtp_depth_fixed = True
        prev = {
            r["step"]: r
            for r in map(json.loads, (out / "long.jsonl").read_text().splitlines())
            if r["profile"] == "novel_en" and r["prompt_tokens"] == 16384
        }
        with (out / "long-repeat.jsonl").open("x") as f:
            for step in (8192, 16384):
                e._engine.engine.scheduler.config.prefill_step_size = step
                r = await measure(e, "novel_en", 2, 16384, 32)
                vs_self = first(r["ids"], prev[step]["ids"])
                vs_narrow = first(r["ids"], prev[8192]["ids"])
                print(step, r["chunks"], r["ttft_ms"], vs_self, vs_narrow)
                save(f, dict(**r, step=step, vs_self=vs_self, vs_narrow=vs_narrow))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", action="store_true")
    asyncio.run(run(parser.parse_args().split))
