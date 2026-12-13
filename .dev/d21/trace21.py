import asyncio
import json
import sys
from contextlib import ExitStack, nullcontext
from unittest.mock import patch

import mlx.core as mx
from common20 import D, measure
from engine import first, session
from gates import tiled

out = D / "results/d21"


async def run(gdn_only):
    prev = {
        r["step"]: r["ids"]
        for r in map(
            json.loads, (D / "results/d20/long-repeat.jsonl").read_text().splitlines()
        )
    }
    async with session(stock=True) as (e, _):
        layers = e._adapter._language_model.model.layers
        objs = {}
        for i, b in enumerate(layers):
            for key, mod in [
                (
                    "gdn" if b.is_linear else "qsa",
                    b.linear_attn if b.is_linear else b.self_attn,
                ),
                ("moe", b.mlp),
            ]:
                objs[id(mod)] = (i, key)
        refs = {}

        def spy(orig):
            def call(obj, x, *args, **kw):
                y = orig(obj, x, *args, **kw)
                if id(obj) in objs and x.shape[1] > 4096:
                    i, key = objs[id(obj)]
                    for suffix, a in [("in", x), ("out", y)]:
                        name = f"{i}-{key}-{suffix}"
                        if step == 8192:
                            refs.setdefault(name, []).append(a)
                        else:
                            ref = mx.concatenate(refs.pop(name), axis=1)
                            assert ref.shape == a.shape
                            diff = mx.abs(a.astype(mx.float32) - ref.astype(mx.float32))
                            maxima = mx.max(diff, axis=(0, 2))
                            mask = maxima != 0
                            data = [
                                mx.argmax(mask),
                                mx.sum(mask),
                                mx.max(maxima),
                                mx.max(maxima[:8192]),
                                mx.max(maxima[8192:]),
                                mx.sum(diff != 0),
                            ]
                            mx.eval(data)
                            row = dict(
                                zip(
                                    (
                                        "first0",
                                        "rows",
                                        "max",
                                        "left",
                                        "right",
                                        "elements",
                                    ),
                                    [v.item() for v in data],
                                )
                            )
                            if not row["rows"]:
                                row["first0"] = None
                            print(name, row)
                            metrics[name] = row
                return y

            return call

        metrics = {}
        result = {}
        with ExitStack() as stack, tiled(layers, "gdn") if gdn_only else nullcontext():
            for cls in {
                type(b.linear_attn if b.is_linear else b.self_attn) for b in layers
            } | {type(layers[0].mlp)}:
                stack.enter_context(patch.object(cls, "__call__", spy(cls.__call__)))
            for step in (8192, 16384):
                e._engine.engine.scheduler.config.prefill_step_size = step
                r = await measure(e, "novel_en", 2, 16384, 32)
                result[step] = r
                print(
                    step,
                    r["chunks"],
                    r["ids"][:16],
                    first(r["ids"], prev[step]),
                    len(refs),
                )
        (out / ("retiled.json" if gdn_only else "trace.json")).write_text(
            json.dumps(dict(metrics=metrics, result=result))
        )
        assert (
            result[8192]["ids"] == prev[8192]
            and (
                first(result[16384]["ids"], prev[8192]) == 5
                if gdn_only
                else result[16384]["ids"] == prev[16384]
            )
            and len(metrics) == 160
            and not refs
        )


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1:] == ["gdn"]))
