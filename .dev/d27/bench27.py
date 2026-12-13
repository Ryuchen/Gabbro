import asyncio
import json
import sys
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from bench_resources import request_stats
from install23 import install
from micro23 import D, mx, use_extension

out = D / "results/d27"


@contextmanager
def replay_spike(bg, events, enabled):
    if not enabled:
        yield
        return
    initial = {1: 38.326, 2: 48.542}
    old = bg._DepthController.observe

    def observe(ctrl, used, accepted, cycle_ms, time_sample=True):
        cost = initial.pop(used, cycle_ms) if time_sample else cycle_ms
        old(ctrl, used, accepted, cost, time_sample=time_sample)
        events[-1]["actual_ms"] = cycle_ms

    with patch.object(bg._DepthController, "observe", observe):
        yield
    assert not initial


async def main():
    fast = use_extension()
    from common20 import save
    from engine import _run_single_test, bg, first, ids, session
    from measure23 import Request, lib
    from runtime27 import install27
    from split26 import split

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
        tag = sys.argv[1] if len(sys.argv) > 1 else "short"
        assert tag in ("short", "long", "steady", "confirm", "stress")
        with (out / (tag + ".jsonl")).open("x") as f:
            e._engine.engine.scheduler.config.prefill_step_size = 8192
            a = e._adapter
            lm = a._language_model
            serial = 0
            orig = bg._run_verify_cycle_chain

            async def sample(mode, prof, j, n, warm=False):
                nonlocal serial
                serial += 1
                for attr in (
                    "_omlx_mtp_depth_seed",
                    "_omlx_mtp_loop_tax",
                    "_omlx_mtp_loop_tax_ts",
                ):
                    if hasattr(a, attr):
                        delattr(a, attr)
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
                    deferred = max(deferred, getattr(s.controller, "deferred", 0))
                    return y

                with (
                    install27(mode, events) as kernel_hits,
                    replay_spike(bg, events, tag == "stress" and not warm),
                    install(fast) as hits,
                    split(tag == "steady") as stats,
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
                    kernel_hits,
                )
                save(
                    f,
                    dict(
                        **row,
                        **resource,
                        split=stats,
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

                if mode != "base":
                    assert sum(kernel_hits[k] for k in ("head2", "head3", "head4")) > 0
                assert diff is None

            if tag == "stress":
                await sample("both", "novel_en", 1, 512, True)
                for mode in ("both", "refresh", "refresh", "both"):
                    await sample(mode, "novel_en", 1, 512)
                return
            if tag in ("short", "confirm"):
                modes = (
                    ["base", "head", "both"] if tag == "short" else ["base", "refresh"]
                )
                for mode in modes:
                    await sample(mode, "code_python", 0, 512, True)
                for j in (1, 2, 3):
                    for i, prof in enumerate(("code_python", "novel_en")):
                        k = (i + j) % len(modes)
                        for mode in modes[k:] + modes[:k]:
                            await sample(mode, prof, j, 512)
                return
            for i, (prof, j) in enumerate([("novel_en", 2), ("code_python", 1)]):
                if i and tag == "steady":
                    break
                candidate = "head" if tag == "steady" else "refresh"
                await sample(candidate, prof, j, 8192, True)
                modes = ["base", candidate]
                if i:
                    modes.reverse()
                for mode in modes + modes[::-1]:
                    await sample(mode, prof, j, 8192)


asyncio.run(main())
