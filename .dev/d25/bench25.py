import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from bench_resources import request_stats
from install23 import install
from micro23 import D, mx, use_extension

out = D / "results/d25"


async def main():
    fast = use_extension()
    from common20 import save
    from control import mode_context
    from engine import _run_single_test, bg, first, ids, session
    from measure23 import Request, lib
    from strategy import depth_strategy

    lib.gpu_install()
    refs = {
        (r["profile"], r["trial"]): r["ids"]
        for r in map(
            json.loads, (D / "results/d19/serial.jsonl").read_text().splitlines()
        )
        if r["prompt_tokens"] == 512
    }
    async with session(stock=True) as (e, _):
        tag = sys.argv[1] if len(sys.argv) > 1 else "run"
        if tag not in ("run", "verify", "holdout"):
            raise ValueError(tag)
        extra = tag != "run"
        holdout = tag == "holdout"
        with (out / (tag + ".jsonl")).open("x") as f:
            e._engine.engine.scheduler.config.prefill_step_size = 8192
            a = e._adapter
            lm = a._language_model
            serial = 0
            orig = bg._run_verify_cycle_chain

            async def sample(mode, prof, j, n, warm=False):
                nonlocal serial
                serial += 1
                if hasattr(a, "_omlx_mtp_depth_seed"):
                    del a._omlx_mtp_depth_seed
                depth = 3 if mode in ("base", "boost", "direct") else 2
                fixed = mode == "fixed"
                lm._omlx_mtp_depth = depth
                lm._omlx_mtp_depth_fixed = fixed
                assert (
                    bg._mtp_depth_fixed(a) == fixed
                    and bg._resolve_mtp_chain_depth(a)[1] == depth
                )
                p = ids(e, n, prof, j)
                trace = Request(e)
                hist = Counter()
                deferred = 0

                def cycle(b, s, **kw):
                    nonlocal deferred
                    hist[int(s.drafts.size)] += 1
                    y = orig(b, s, **kw)
                    deferred = max(deferred, getattr(s.controller, "deferred", 0))
                    return y

                with (
                    depth_strategy(mode == "boost"),
                    install(fast, mode != "base") as hits,
                    mode_context("paired" if mode == "paired" else "base"),
                    patch.object(bg, "_run_verify_cycle_chain", cycle),
                ):
                    async with request_stats(lib, mx, trace, serial) as resource:
                        row = await _run_single_test(trace, p, 32 if warm else 128, n)
                diff = (
                    first(trace.ids, refs[prof, j])
                    if not warm and n == 512 and not holdout
                    else None
                )
                print(
                    serial,
                    prof,
                    n,
                    mode,
                    row["ttft_ms"],
                    row["gen_tps"],
                    len(hits),
                    dict(hist),
                    diff,
                    deferred,
                )
                save(
                    f,
                    dict(
                        **row,
                        **resource,
                        mode=mode,
                        serial=serial,
                        profile=prof,
                        trial=j,
                        warm=warm,
                        hits=len(hits),
                        depths=hist,
                        deferred=deferred,
                        ids=trace.ids,
                        divergence=diff,
                        chunks=trace.last.benchmark_prefill_chunks,
                    ),
                )
                assert (
                    not row["cached_tokens"]
                    and hist
                    and len(trace.ids) == row["completion_tokens"]
                    and (not warm or row["completion_tokens"] == 32)
                )

            profiles = ["code_python", "code_mixed" if holdout else "novel_en"]
            modes = ["base", "boost"] if extra else ["base", "fixed", "paired"]
            for m in modes:
                await sample(m, profiles[0], 0, 512, True)
            for j in range(4, 8) if holdout else range(1, 4):
                for i, prof in enumerate(profiles):
                    shift = (j + i) % len(modes)
                    for m in modes[shift:] + modes[:shift]:
                        await sample(m, prof, j, 512)
            if holdout:
                return
            for i, prof in enumerate(profiles):
                j = i + 1
                await sample("boost" if extra else "fixed", prof, j, 8192, True)
                seq = modes if i == 0 else modes[::-1]
                for m in seq + seq[::-1]:
                    await sample(m, prof, j, 8192)


if __name__ == "__main__":
    asyncio.run(main())
