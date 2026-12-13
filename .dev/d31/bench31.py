import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from qsa28 import D, mx
from trace28 import traced as request_stats

out = D / "results/d31"


async def main():
    tag = sys.argv[1]
    from gemm31 import install_gemm, preload
    from qsa28 import dispatch, extension

    if tag == "long":
        preload()
    fast = extension()
    from common20 import save
    from cost31 import control
    from dynamic31 import vocab
    from engine import _run_single_test, bg, first, ids, session
    from measure23 import Request, lib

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
    for row in map(
        json.loads, (D / "results/d30/repeat.jsonl").read_text().splitlines()
    ):
        if not row["warm"] and row["mode"] == "base":
            short[row["profile"], row["trial"]] = row["ids"]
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
                fixed = False
                depth = 1 if fixed and prof == "novel_en" else 3
                lm._omlx_mtp_depth = depth
                lm._omlx_mtp_depth_fixed = fixed
                assert (
                    bg._mtp_depth_fixed(a) == fixed
                    and bg._resolve_mtp_chain_depth(a)[1] == depth
                )
                if j >= 1000:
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
                    control(mode, events) as kernel_hits,
                    install_gemm((31, 31) if mode in ("gemm", "all") else None) as gh,
                    vocab(
                        "reuse"
                        if mode in ("combo", "all")
                        else mode
                        if mode in ("dynamic", "reuse", "guard")
                        else "base"
                    ) as head_stats,
                    dispatch(fast, tile) as hits,
                    patch.object(bg, "_run_verify_cycle_chain", cycle),
                ):
                    async with request_stats(lib, mx, trace, serial) as resource:
                        row = await _run_single_test(trace, p, 32 if warm else 128, n)
                proposed = sum(sum(st.depth_drafted) for st in records.values())
                accepted = sum(sum(st.depth_accepted) for st in records.values())
                if j >= 1000 and not warm:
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
                    dict(head_stats),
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
                        head_stats=head_stats,
                        gemm_hits=gh,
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
                if mode in ("all", "gemm"):
                    assert gh == {"31": 80}, gh
                assert diff is None
                assert len(hits) == (22 if n == 8192 else 0)

            if tag == "long":
                for p, j, order in [
                    ("novel_en", 2, ["base", "gemm", "all"]),
                    ("code_python", 1, ["all", "base", "gemm"]),
                ]:
                    await sample("all", p, j, 8192, True)
                    for m in order + order[::-1]:
                        await sample(m, p, j, 8192)
                return
            cases = [
                ("code_python", 12000),
                ("code_mixed", 5000),
                ("code_python", 75000),
                ("code_mixed", 22000),
                ("code_python", 180000),
                ("code_mixed", 136000),
                ("novel_en", 2),
                ("code_python", 4),
            ]
            if tag in ("fresh", "confirm"):
                cases = [
                    ("code_python", 299000),
                    ("novel_en", 105000),
                    ("code_mixed", 414000),
                    ("novel_ja", 20000),
                    ("code_python", 712000),
                    ("code_mixed", 822000),
                    ("novel_ko", 58000),
                    ("novel_en", 370000),
                ]
            if tag == "confirm":
                for i, (p, j) in enumerate(cases):
                    await sample("combo", p, j, 512, True)
                    order = ["base", "combo"] if i % 2 == 0 else ["combo", "base"]
                    for m in order + order[::-1]:
                        await sample(m, p, j, 512)
                return
            modes = {
                "fresh": ["base", "reuse", "combo"],
                "dynamic": ["base", "dynamic"],
                "reuse": ["base", "reuse"],
                "cost": ["base", "cost", "combo"],
            }[tag]
            await sample(modes[-1], *cases[0], 512, True)
            for i, (p, j) in enumerate(cases):
                order = modes[i % 3 :] + modes[: i % 3] if len(modes) == 3 else modes
                for m in order if (i % 2 == 0) == (tag != "reuse") else order[::-1]:
                    await sample(m, p, j, 512)


asyncio.run(main())
