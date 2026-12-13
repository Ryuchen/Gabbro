import asyncio
import json
from contextlib import ExitStack, nullcontext
from unittest.mock import patch

import mlx.core as mx
from common20 import D, measure
from engine import first, ids, session
from gates import tiled
from gdn import analyze, compare

out = D / "results/d21"


async def run():
    prev = json.loads((out / "trace.json").read_text())["result"]["8192"]["ids"]
    async with session(stock=True) as (e, _):
        lm = e._adapter._language_model
        layers = lm.model.layers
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
                        if mode == "ref":
                            refs.setdefault(name, []).append(a)
                        else:
                            ref = mx.concatenate(refs[name], axis=1)
                            if mx.array_equal(ref, a).item():
                                metrics[name] = 0
                            else:
                                metrics[name] = (
                                    compare(ref, a) if not any(metrics.values()) else 1
                                )
                                if isinstance(metrics[name], dict):
                                    print("mismatch", mode, name, metrics[name])
                return y

            return call

        def expert_check():
            x = mx.concatenate(refs["0-moe-in"], axis=1)
            block = layers[0].mlp
            values = {}
            for name in ("gate", "shared_expert_gate", "shared_expert"):
                module = getattr(block, name)
                a = mx.concatenate(
                    [
                        module(mx.contiguous(x[:, :8192])),
                        module(mx.contiguous(x[:, 8192:])),
                    ],
                    axis=1,
                )
                b = module(x)
                values[name] = compare(a, b)
                print(name, type(module), values[name])
            (out / "expert.json").write_text(json.dumps(values))

        modes = ["ref", "shared"]
        for mode in modes:
            metrics = {}
            with (
                ExitStack() as stack,
                nullcontext([]) if mode == "ref" else tiled(layers, mode) as hits,
            ):
                for cls in {
                    type(b.linear_attn if b.is_linear else b.self_attn) for b in layers
                } | {type(layers[0].mlp)}:
                    stack.enter_context(
                        patch.object(cls, "__call__", spy(cls.__call__))
                    )
                e._engine.engine.scheduler.config.prefill_step_size = (
                    8192 if mode == "ref" else 16384
                )
                r = await measure(e, "novel_en", 2, 16384, 32)
                pos = first(r["ids"], prev)
                print(
                    mode,
                    len(hits),
                    r["chunks"],
                    pos,
                    len(metrics),
                    sum(v == 0 for v in metrics.values()),
                )
            (out / (mode + ".json")).write_text(
                json.dumps(dict(metrics=metrics, result=r, hits=len(hits), first=pos))
            )
            if mode == "ref":
                assert not pos and len(refs) == 160
                await asyncio.get_running_loop().run_in_executor(
                    e._engine._mlx_executor, expert_check
                )
                continue
            assert len(metrics) == 160 and not any(metrics.values())
            assert pos is None and len(hits) == 100
        refs.clear()
        await asyncio.get_running_loop().run_in_executor(
            e._engine._mlx_executor, analyze, lm, ids(e, 16384, "novel_en", 2)
        )


if __name__ == "__main__":
    asyncio.run(run())
