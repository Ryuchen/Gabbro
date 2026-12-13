import asyncio
from unittest.mock import patch

from bench_resources import process_stats
from qsa28 import D, extension, mx


async def main():
    extension()
    from common20 import measure, save
    from engine import session
    from runtime27 import install27, rd

    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        lm._omlx_mtp_depth_fixed = True
        with (D / "results/d29/routes.jsonl").open("x") as f:
            for profile in ("code_python", "novel_en"):
                for m in (2, 3, 4):
                    lm._omlx_mtp_depth = m - 1
                    seen = []
                    with install27("refresh"):
                        orig = rd.routed_window

                        def capture(p, x, ids, scores, m=m, seen=seen, orig=orig):
                            if x.shape[0] == m:
                                seen.append(ids)
                            return orig(p, x, ids, scores)

                        with (
                            patch.object(rd, "routed_window", capture),
                            process_stats() as metrics,
                        ):
                            row = await measure(e, profile, 2, 512, 64)
                    assert seen and len(seen) % 40 == 0
                    a = mx.stack(seen).tolist()
                    total = len(a) * 8 * m
                    repeats = sum(8 * m - len(set(sum(k, []))) for k in a)
                    fixed = sum(
                        8 - sum(x != y for x, y in zip(prev, nxt))
                        for k in a
                        for prev, nxt in zip(k, k[1:])
                    )
                    matches = sum(
                        len(set(prev) & set(nxt))
                        for k in a
                        for prev, nxt in zip(k, k[1:])
                    )
                    print(
                        profile,
                        m,
                        len(a),
                        round(100 * repeats / total, 1),
                        round(100 * matches / (len(a) * (m - 1) * 8), 1),
                        round(100 * fixed / matches, 1),
                    )
                    save(
                        f,
                        dict(
                            m=m,
                            profile=profile,
                            route=a,
                            total=total,
                            repeats=repeats,
                            fixed=fixed,
                            matches=matches,
                            metrics=metrics,
                            request=row,
                        ),
                    )


asyncio.run(main())
