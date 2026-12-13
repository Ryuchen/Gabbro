import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from qsa28 import D, mx
from trace28 import traced as request_stats

out = D / "results/d29"


async def main():
    tag = sys.argv[1]
    from qsa28 import dispatch, extension

    fast = extension()
    from common20 import save
    from control29 import install
    from engine import _run_single_test, bg, first, ids, session
    from gdn29 import install_gdn
    from measure23 import Request, lib
    from pipe29 import install_rec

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

            async def sample(mode, prof, j, n, warm=False, tile=72):
                nonlocal serial
                serial += 1
                for attr in (
                    "_omlx_mtp_depth_seed",
                    "_omlx_mtp_loop_tax",
                    "_omlx_mtp_loop_tax_ts",
                ):
                    if hasattr(a, attr):
                        delattr(a, attr)
                depth = 3
                fixed = False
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
                    deferred = max(deferred, getattr(s.controller, "partial_steps", 0))
                    return y

                with (
                    install("base" if mode == "rec" else mode, events) as kernel_hits,
                    install_rec("8x16" if mode == "rec" else None) as rec_hits,
                    install_gdn(
                        *(
                            ("r8", "h16")
                            if mode in ("both", "gdn")
                            else ("base", "base")
                        )
                    ) as gdn_hits,
                    dispatch(fast, tile) as hits,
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
                    gdn_hits,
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
                        partial_steps=deferred,
                        gdn_hits=gdn_hits,
                        rec_hits=rec_hits,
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
                if mode == "rec":
                    assert rec_hits
                assert len(hits) == (22 if n == 8192 else 0)

            if tag == "rec":
                await sample("rec", "novel_en", 2, 8192, True)
                for mode in ("rec", "base", "base", "rec"):
                    await sample(mode, "novel_en", 2, 8192)
                return
            if tag == "repeat":
                await sample("base", "novel_en", 3, 512, True)
                for j in (3, 2, 1):
                    modes = ["both", "base"] if j % 2 else ["base", "both"]
                    for mode in modes + modes[::-1]:
                        await sample(mode, "novel_en", j, 512)
                return
            if tag == "isolate":
                await sample("stable", "novel_en", 1, 512, True)
                for j in (3, 2, 1):
                    modes = ["stable", "base"] if j % 2 else ["base", "stable"]
                    for mode in modes + modes[::-1]:
                        await sample(mode, "novel_en", j, 512)
                return
            if tag == "screen":
                await sample("base", "novel_en", 1, 512, True)
                modes = ["base", "short", "hold"]
                for j in (1, 2, 3):
                    for mode in modes[j:] + modes[:j]:
                        await sample(mode, "novel_en", j, 512)
                return
            await trials(sample, tag)


async def trials(sample, tag):
    assert tag in ("confirm", "long")
    n = 8192 if tag == "long" else 512
    cases = (
        [("novel_en", 2), ("code_python", 1)]
        if n == 8192
        else [(p, j) for j in (1, 2, 3) for p in ("novel_en", "code_python")]
    )
    for i, (p, j) in enumerate(cases):
        if i < 2:
            await sample("both", p, j, n, True)
        modes = ["base", "both"]
        if (i // 2 + i) % 2:
            modes.reverse()
        for mode in modes + modes[::-1]:
            await sample(mode, p, j, n)


asyncio.run(main())
