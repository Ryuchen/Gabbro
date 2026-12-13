import asyncio
import json
import random
import time
from statistics import median
from unittest.mock import patch

import mlx.core as mx
from common20 import measure, out
from engine import session
from moe import convert, rd


async def run():
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        samples = {}
        raw = rd.routed_window
        chosen = [0, 13, 26, 39]
        for m, prof in [(2, "novel_en"), (3, "code_python")]:
            lm._omlx_mtp_depth = m - 1
            cases = []

            def snap(p, x, ids, scores, m=m, cases=cases):
                if x.shape[0] == m and len(cases) < 40 * 6:
                    cases.append((p, x, ids, scores))
                return raw(p, x, ids, scores)

            with patch.object(rd, "routed_window", snap):
                await measure(e, prof, 1, 512, 48)
            assert len(cases) == 240, len(cases)
            for i in chosen:
                block = lm.model.layers[i].mlp
                p = block.__dict__["_omlx_routed_decode_plan"][-1]
                for plan, *args in cases[i::40]:
                    assert p is plan
                    mx.eval(args)
                    samples.setdefault((m, i), []).append(args)
        result = {}
        for i in chosen:
            block = lm.model.layers[i].mlp
            p = block.__dict__["_omlx_routed_decode_plan"][-1]
            plans = {}
            for mode in ("base", "scale", "row", "p8", "p16", "p32"):
                plans[mode] = convert(p, block, mode)
            for m in (2, 3):
                data = samples[m, i]

                def play(name, repeat=1, plans=plans, data=data):
                    outputs = [
                        raw(plans[name], *args) for _ in range(repeat) for args in data
                    ]
                    mx.eval(outputs)
                    return outputs

                ref = mx.stack(play("base")).view(mx.uint16)
                stats = {}
                for name in plans:
                    y = mx.stack(play(name)).view(mx.uint16)
                    delta = mx.sum(y != ref).item()
                    stats[name] = dict(mismatch=delta, size=y.size, us=[])
                    if delta:
                        print("mismatch", i, m, name, delta)
                order = list(plans)
                rng = random.Random(m + 20 * i)
                for _ in range(9):
                    rng.shuffle(order)
                    for name in order:
                        if stats[name]["mismatch"]:
                            continue
                        start = time.perf_counter()
                        play(name, 4)
                        stats[name]["us"].append(
                            (time.perf_counter() - start) * 1e6 / (4 * len(data))
                        )
                print(
                    i,
                    m,
                    {k: round(median(v["us"]), 2) for k, v in stats.items() if v["us"]},
                )
                result[f"{i}-{m}"] = stats
                (out / "replay.json").write_text(json.dumps(result))
            plans.clear()
            mx.clear_cache()


asyncio.run(run())
