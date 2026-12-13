import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from install23 import install
from micro23 import D, mx, use_extension
from schedule28 import CADENCE, cadence
from trace28 import traced as request_stats

out = D / "results/d28"


async def main():
    tag = sys.argv[1]
    if tag == "screen":
        fast = use_extension()
    else:
        from qsa28 import extension

        fast = extension()
    from common20 import save
    from engine import _run_single_test, bg, first, ids, session
    from measure23 import Request, lib
    from runtime27 import install27

    lib.gpu_install()
    refs = {
        r["profile"]: r["ids"]
        for r in map(
            json.loads, (D / "results/d25/verify.jsonl").read_text().splitlines()
        )
        if not r["warm"] and r["prompt_tokens"] == 8192 and r["mode"] == "boost"
    }
    short = {
        (r["profile"], r["trial"]): r["ids"]
        for r in map(
            json.loads, (D / "results/d19/serial.jsonl").read_text().splitlines()
        )
        if r["prompt_tokens"] == 512
    }
    async with session(stock=True) as (e, _):
        with (out / (tag + ".jsonl")).open("x") as f:
            e._engine.engine.scheduler.config.prefill_step_size = 8192
            a = e._adapter
            lm = a._language_model
            serial = 0
            orig = bg._run_verify_cycle_chain

            async def sample(mode, prof, j, n, warm=False, tile=65, k=None):
                nonlocal serial
                serial += 1
                for attr in (
                    "_omlx_mtp_depth_seed",
                    "_omlx_mtp_loop_tax",
                    "_omlx_mtp_loop_tax_ts",
                ):
                    if hasattr(a, attr):
                        delattr(a, attr)
                depth = 1 if tag == "screen" and prof == "novel_en" else 3
                fixed = tag in ("screen", "depth", "steady")
                if k:
                    depth = k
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
                spans = []

                def cycle(b, s, **kw):
                    nonlocal deferred
                    hist[int(s.drafts.size)] += 1
                    start = lib.gpu_now()
                    y = orig(b, s, **kw)
                    spans.append((start, lib.gpu_now()))
                    deferred = max(deferred, getattr(s.controller, "deferred", 0))
                    return y

                with (
                    install27("refresh", events) as kernel_hits,
                    cadence(mode),
                    install(fast) if tag == "screen" else dispatch(fast, tile) as hits,
                    patch.object(bg, "_run_verify_cycle_chain", cycle),
                ):
                    async with request_stats(lib, mx, trace, serial) as resource:
                        row = await _run_single_test(trace, p, 32 if warm else 128, n)
                diff = (
                    first(trace.ids, refs[prof] if n == 8192 else short[prof, j])
                    if not warm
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
                    tile,
                )
                save(
                    f,
                    dict(
                        **row,
                        **resource,
                        spans=spans,
                        tile=tile,
                        kernels=kernel_hits,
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

                if not warm and depth <= 3:
                    assert sum(kernel_hits[k] for k in ("head2", "head3", "head4")) > 0
                assert diff is None
                assert len(hits) == (22 if n == 8192 else 0)

            if tag == "screen":
                modes = list(CADENCE)
                for prof in ("code_python", "novel_en"):
                    await sample("normal", prof, 0, 512, True)
                    for j in (1, 2, 3):
                        order = modes[j:] + modes[:j]
                        for mode in order:
                            await sample(mode, prof, j, 512)
                return
            from qsa28 import dispatch

            if tag == "steady":
                await sample("normal", "novel_en", 2, 8192, True, 65, 1)
                for tile in (72, 65, 65, 72):
                    await sample("normal", "novel_en", 2, 8192, False, tile, 1)
                return
            if tag == "depth":
                levels = [3, 4, 5, 7]
                for k in levels:
                    await sample("normal", "code_python", 1, 512, True, k=k)
                for j in (1, 2, 3):
                    for k in levels[j:] + levels[:j]:
                        await sample("normal", "code_python", j, 512, k=k)
                return
            await final_trials(sample, tag)


async def final_trials(sample, tag):
    assert tag in ("confirm", "long")
    n = 512 if tag == "confirm" else 8192
    cases = (
        [(p, j) for j in (1, 2, 3) for p in ("novel_en", "code_python")]
        if n == 512
        else [("novel_en", 2), ("code_python", 1)]
    )
    for i, (p, j) in enumerate(cases):
        modes = [("normal", 65), ("medium", 65) if n == 512 else ("normal", 72)]
        if i % 2:
            modes.reverse()
        if i < 2:
            await sample(modes[0][0], p, j, n, True, 72 if n == 8192 else 65)
        for mode, tile in modes + modes[::-1]:
            await sample(mode, p, j, n, False, tile)


asyncio.run(main())
