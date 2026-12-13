"""Compare the partial draft projection against every original Q6 row on the same hidden inputs."""

import asyncio
import os
import random
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bench_resources import coverage, intervals, process_stats
from qsa28 import D, extension, mx


async def main():
    extension()
    from common20 import measure, save
    from engine import session
    from head30 import Slice, bg, extra_ids, sizes
    from measure23 import lib
    from runtime27 import install27

    lib.gpu_install()
    rng = random.Random(30)
    raw = bg._chain_next_drafts
    greedy = bg._CoarseDraftHead.greedy_token
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        lm._omlx_mtp_depth_fixed = True
        with (D / "results/d30/shadow.jsonl").open("x") as f:
            for profile, j in [("code_python", 2), ("novel_en", 2), ("code_mixed", 5)]:
                lm._omlx_mtp_depth = 1 if profile == "novel_en" else 3
                history = []
                xs = []

                def capture(batch, s, *a, history=history, **kw):
                    if not history:
                        history.extend(batch.tokens[0])
                    return raw(batch, s, *a, **kw)

                def keep(head, h, xs=xs):
                    if len(xs) < 48:
                        xs.append((head, h))
                    return greedy(head, h)

                with (
                    patch.object(bg, "_chain_next_drafts", capture),
                    patch.object(bg._CoarseDraftHead, "greedy_token", keep),
                    install27("refresh"),
                ):
                    await measure(e, profile, j, 512, 112)
                assert len(xs) == 48 and history
                head = lm.lm_head
                w = (head.weight, head.scales, head.biases)
                ref = [Slice.score(h[:, -1, :], w) for _, h in xs]
                mx.eval(ref)
                subsets = {k: Slice(head, k, history) for k in sizes}
                for k, sub in subsets.items():
                    extra = extra_ids(history, sub.n) if sub.extra is not None else []
                    selected = mx.concatenate(
                        [
                            mx.arange(sub.n, dtype=mx.uint32),
                            mx.array(extra, dtype=mx.uint32),
                        ]
                    )
                    checked = []
                    for (_, h), y in zip(xs, ref):
                        row = h[:, -1, :]
                        suby = sub.score(row, sub.prefix)
                        if sub.extra is not None:
                            suby = mx.concatenate(
                                [suby, sub.score(row, sub.extra)[:, : len(extra)]],
                                axis=-1,
                            )
                        checked.append(
                            mx.sum(
                                suby.view(mx.uint16) != y[:, selected].view(mx.uint16)
                            )
                        )
                    delta = sum(mx.stack(checked).tolist())
                    print(profile, k, "extra", len(extra), "differing Q6 scores", delta)
                    assert delta == 0

                def run(k, subsets=subsets, xs=xs, w=w):
                    if k == "full":
                        ys = [
                            mx.argmax(Slice.score(h[:, -1, :], w), axis=-1)
                            for _, h in xs
                        ]
                    elif k == "base":
                        ys = [greedy(head, h) for head, h in xs]
                    else:
                        ys = [subsets[k].predict(h) for _, h in xs]
                    mx.eval(ys)
                    return ys

                modes = ["full", "base", *sizes]
                refids = mx.concatenate(run("full")).tolist()
                stats = {}
                for k in modes:
                    got = mx.concatenate(run(k)).tolist()
                    stats[k] = dict(
                        match=sum(x == y for x, y in zip(got, refids)),
                        extra=subsets[k].count if k in subsets else 0,
                        measurements=[],
                    )
                for _ in range(7):
                    rng.shuffle(modes)
                    for k in modes:
                        lib.gpu_mark(1)
                        with process_stats() as metrics:
                            start = lib.gpu_now()
                            run(k)
                            end = lib.gpu_now()
                        lib.gpu_mark(0)
                        with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                            path = Path(tmp) / "gpu.tsv"
                            while pending := lib.gpu_flush(os.fsencode(path)):
                                assert pending > 0
                                await asyncio.sleep(0.001)
                            metrics["metal_ms"] = coverage(intervals(path), start, end)
                        metrics["us"] = (end - start) * 1e6 / len(xs)
                        stats[k]["measurements"].append(metrics)
                print(
                    profile,
                    {
                        k: (
                            v["match"],
                            round(median(t["us"] for t in v["measurements"])),
                        )
                        for k, v in stats.items()
                    },
                )
                save(
                    f,
                    dict(
                        profile=profile, trial=j, n=len(xs), stats=stats, score_diff=0
                    ),
                )


asyncio.run(main())
