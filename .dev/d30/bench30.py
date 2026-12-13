import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from qsa28 import D, mx
from trace28 import traced as request_stats

out = D / "results/d30"


async def main():
    tag = sys.argv[1]
    from qsa28 import dispatch, extension

    fast = extension()
    from contextlib import nullcontext

    from common20 import save
    from engine import _run_single_test, bg, first, ids, session
    from fuse30 import install_fused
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
    for record in map(
        json.loads, (D / "results/d25/holdout.jsonl").read_text().splitlines()
    ):
        if not record["warm"] and record["mode"] == "base":
            short[record["profile"], record["trial"]] = record["ids"]
    import hashlib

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
                fixed = tag in ("moe", "head")
                depth = 1 if fixed and prof == "novel_en" else 3
                lm._omlx_mtp_depth = depth
                lm._omlx_mtp_depth_fixed = fixed
                assert (
                    bg._mtp_depth_fixed(a) == fixed
                    and bg._resolve_mtp_chain_depth(a)[1] == depth
                )
                if tag in ("offset", "repeat"):
                    body = (
                        D.parent / "omlx/admin/bench_corpora" / (prof + ".txt")
                    ).read_text()
                    p = [int(z) for z in e.tokenizer.encode(body[j : j + 10000])[:n]]
                    assert len(p) == n
                else:
                    p = ids(e, n, prof, j)
                prompt_sha = hashlib.sha256(json.dumps(p).encode()).hexdigest()
                trace = Request(e)
                hist = Counter()
                events = []
                records = {}
                spans = []

                def cycle(b, s, **kw):
                    records[id(s.stats)] = s.stats
                    hist[int(s.drafts.size)] += 1
                    start = lib.gpu_now()
                    y = orig(b, s, **kw)
                    spans.append((start, lib.gpu_now()))
                    return y

                with (
                    install27("refresh", events) as kernel_hits,
                    install_fused(mode in ("fused", "both")) as fused_hits,
                    (
                        nullcontext({}) if tag == "moe" else install_head(mode)
                    ) as head_stats,
                    dispatch(fast, tile) as hits,
                    patch.object(bg, "_run_verify_cycle_chain", cycle),
                ):
                    async with request_stats(lib, mx, trace, serial) as resource:
                        row = await _run_single_test(trace, p, 32 if warm else 128, n)
                proposed = sum(sum(st.depth_drafted) for st in records.values())
                accepted = sum(sum(st.depth_accepted) for st in records.values())
                if tag in ("offset", "repeat") and not warm:
                    short.setdefault((prof, j), trace.ids)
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
                    fused_hits,
                    head_stats,
                )
                save(
                    f,
                    dict(
                        **row,
                        **resource,
                        proposed=proposed,
                        accepted=accepted,
                        spans=spans,
                        tile=tile,
                        prompt_sha=prompt_sha,
                        kernels=kernel_hits,
                        mode=mode,
                        serial=serial,
                        profile=prof,
                        trial=j,
                        warm=warm,
                        hits=len(hits),
                        depths=hist,
                        fused_hits=fused_hits,
                        head_stats=head_stats,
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
                if mode in ("fused", "both"):
                    assert fused_hits
                if tag == "head" and mode != "base":
                    assert head_stats["calls"] > 0
                assert len(hits) == (22 if n == 8192 else 0)

            if tag == "moe":
                for i, prof in enumerate(("novel_en", "code_python")):
                    await sample("fused", prof, 1, 512, True)
                    for j in (1, 2, 3):
                        pair = ["base", "fused"]
                        if (i + j) % 2:
                            pair.reverse()
                        for m in pair:
                            await sample(m, prof, j, 512)
                return
            from head30 import install_head, trials

            if tag in ("offset", "repeat"):
                await sample("both", "code_python", 12000, 512, True)
                for i, (p, j) in enumerate(
                    [
                        ("code_python", 12000),
                        ("code_mixed", 5000),
                        ("code_python", 75000),
                        ("code_mixed", 22000),
                        ("code_python", 180000),
                        ("code_mixed", 136000),
                    ]
                ):
                    if tag == "repeat":
                        order = ["base", "guard", "both"]
                        order = order[i % 3 :] + order[: i % 3]
                        if i % 2:
                            order.reverse()
                        for mode in order + order[::-1]:
                            await sample(mode, p, j, 512)
                        continue
                    for mode in ["base", "both"] if i % 2 == 0 else ["both", "base"]:
                        await sample(mode, p, j, 512)
                return
            await trials(tag, sample)


asyncio.run(main())
