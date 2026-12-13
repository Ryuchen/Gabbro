import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from bench_resources import request_stats
from install23 import install
from micro23 import D, mx, use_extension

out = D / "results/d26"


async def main():
    fast = use_extension()
    from common20 import save
    from control26 import controller
    from engine import _run_single_test, bg, first, ids, session
    from measure23 import Request, lib
    from split26 import split

    lib.gpu_install()
    refs = {
        r["profile"]: r["ids"]
        for r in map(
            json.loads, (D / "results/d25/verify.jsonl").read_text().splitlines()
        )
        if not r["warm"] and r["prompt_tokens"] == 8192 and r["mode"] == "boost"
    }
    async with session(stock=True) as (e, _):
        tag = sys.argv[1] if len(sys.argv) > 1 else "pair"
        assert tag in ("pair", "steady", "repeat")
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
                depth = 1 if tag == "steady" else 3
                fixed = tag == "steady"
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
                events = []

                def cycle(b, s, **kw):
                    nonlocal deferred
                    hist[int(s.drafts.size)] += 1
                    y = orig(b, s, **kw)
                    if s.controller is not None:
                        events.append(
                            (
                                s.controller.cur,
                                dict(s.controller.t),
                                list(s.controller.p),
                            )
                        )
                    deferred = max(deferred, getattr(s.controller, "deferred", 0))
                    return y

                with (
                    controller(mode),
                    install(fast) as hits,
                    split(mode != "boost", check=warm) as stats,
                    patch.object(bg, "_run_verify_cycle_chain", cycle),
                ):
                    async with request_stats(lib, mx, trace, serial) as resource:
                        row = await _run_single_test(trace, p, 32 if warm else 128, n)
                diff = first(trace.ids, refs[prof]) if not warm else None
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
                    stats,
                )
                save(
                    f,
                    dict(
                        **row,
                        **resource,
                        split=stats,
                        mode=mode,
                        serial=serial,
                        profile=prof,
                        trial=j,
                        warm=warm,
                        hits=len(hits),
                        depths=hist,
                        deferred=deferred,
                        events=events,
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

                if mode != "boost":
                    assert stats["hits"] > 0 and stats["delta"] == 0
                assert diff is None

            for i, (prof, j) in enumerate([("novel_en", 2), ("code_python", 1)]):
                if i and tag != "pair":
                    break
                candidate = "repeat" if tag == "repeat" else "split"
                await sample(candidate, prof, j, 8192, True)
                modes = ["boost", candidate]
                if i:
                    modes.reverse()
                for mode in modes + modes[::-1]:
                    await sample(mode, prof, j, 8192)


asyncio.run(main())
