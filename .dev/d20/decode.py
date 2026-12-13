import asyncio
import ctypes
import json
import os
from collections import Counter
from unittest.mock import patch

import mlx.core as mx
from common20 import D, measure, out, save
from control import PairedDepth
from engine import first, session

from omlx.patches.mlx_lm_mtp import batch_generator as bg

lib = ctypes.CDLL(str(D / "gpu/times.dylib"))
lib.gpu_now.restype = ctypes.c_double
orig = bg._DepthController
cycle = bg._run_verify_cycle_chain


async def run():
    lib.gpu_install()
    refs = {
        (r["profile"], r["trial"]): r["ids"]
        for r in map(
            json.loads, (D / "results/d19/serial.jsonl").read_text().splitlines()
        )
    }
    async with session(stock=True) as (e, _):
        from mlx_vlm.models.qwen4_exp import language as lang

        assert lang._EAGER_DISPATCH and (
            lang._EAGER_DISPATCH_WARMUP,
            lang._EAGER_DISPATCH_EVERY,
        ) == (6, 3)
        lm = e._adapter._language_model
        lm._omlx_mtp_depth = 2
        lm._omlx_mtp_depth_fixed = False
        step = 0
        with (out / "decode.jsonl").open("x") as f:
            for j in range(4):
                for prof in ["code_python", "novel_en"] if j else ["code_python"]:
                    modes = ["base", "paired", "batch", "both"]
                    for mode in modes[j:] + modes[:j]:
                        step += 1
                        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                            del e._adapter._omlx_mtp_depth_seed
                        counts = Counter()
                        cycles = []

                        def trace(b, s, counts=counts, cycles=cycles, **kw):
                            k = s.drafts.size
                            ctr = s.controller
                            if ctr:
                                counts[type(ctr).__name__] += 1
                            t = lib.gpu_now()
                            cycle(b, s, **kw)
                            cycles.append([t, lib.gpu_now(), k, len(s.queue)])

                        ctrl = PairedDepth if mode in ("paired", "both") else orig
                        warm, interval = (3, 6) if mode in ("batch", "both") else (6, 3)
                        with (
                            patch.object(bg, "_DepthController", ctrl),
                            patch.object(bg, "_run_verify_cycle_chain", trace),
                            patch.object(lang, "_EAGER_DISPATCH_WARMUP", warm),
                            patch.object(lang, "_EAGER_DISPATCH_EVERY", interval),
                        ):
                            lib.gpu_mark(step)
                            r = await measure(e, prof, j, 512, 128 if j else 32)
                            lib.gpu_mark(0)
                        mx.synchronize()
                        while pending := lib.gpu_flush(
                            os.fsencode(out / "commands.tsv")
                        ):
                            if pending < 0:
                                raise OSError("Failed to write Metal trace")
                            await asyncio.sleep(0.01)
                        assert counts[ctrl.__name__] > 0 and cycles
                        pos = first(r["ids"], refs[prof, j]) if j else None
                        print(
                            step,
                            prof,
                            j,
                            mode,
                            r["gen_tps"],
                            dict(Counter(c[2] for c in cycles)),
                            pos,
                        )
                        save(
                            f, dict(**r, mode=mode, step=step, cycles=cycles, first=pos)
                        )


if __name__ == "__main__":
    asyncio.run(run())
