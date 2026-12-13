import asyncio
import time
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import mlx.core as mx
from common20 import measure, save
from engine import session
from measure23 import out, refs


async def main():
    async with session(stock=True) as (e, _):
        from omlx.patches import qwen35_moe_weighted_sum as mws

        e._engine.engine.scheduler.config.prefill_step_size = 8192
        layers = e._adapter._language_model.model.layers
        objs = {}
        classes = set()
        for i, b in enumerate(layers):
            for name, obj in [
                ("moe", b.mlp),
                ("hc", b.attn_hyper_connection),
                ("hc", b.mlp_hyper_connection),
                ("gdn", b.linear_attn) if b.is_linear else ("qsa", b.self_attn),
                ("ple", b.get("ple")),
            ]:
                if obj is not None:
                    classes.add(type(obj))
                    objs[id(obj)] = (i, name)

        def timed(fn):
            def call(obj, x, *args, **kw):
                if id(obj) not in objs or x.shape[1] < 4096:
                    return fn(obj, x, *args, **kw)
                i, key = objs[id(obj)]
                mx.eval(x, *(kw.get("write") or ()))
                start = time.perf_counter()
                y = fn(obj, x, *args, **kw)
                mx.eval(y)
                events.append(
                    (key, i, x.shape[1], (time.perf_counter() - start) * 1000)
                )
                return y

            return call

        orig = mws._project_sorted

        def projection(proj, x, idx, blocks):
            if blocks is None or idx.size < 32768:
                return orig(proj, x, idx, blocks)
            mx.eval(x, idx, *blocks[:2])
            start = time.perf_counter()
            y = orig(proj, x, idx, blocks)
            mx.eval(y)
            events.append(
                (
                    "gate_up" if proj.input_dims == 2048 else "down",
                    blocks[2],
                    idx.size,
                    (time.perf_counter() - start) * 1000,
                )
            )
            return y

        await measure(e, "code_python", 0, 1024, 12)
        with ExitStack() as stack, (out / "modules.jsonl").open("x") as f:
            for cls in classes:
                stack.enter_context(patch.object(cls, "__call__", timed(cls.__call__)))
            stack.enter_context(patch.object(mws, "_project_sorted", projection))
            for profile, j in [("novel_en", 2), ("code_python", 1)]:
                events = []
                row = await measure(e, profile, j, 16384, 32)
                save(f, dict(**row, events=events))
                print(
                    profile,
                    row["ttft_ms"],
                    Counter(k for k, *_ in events),
                    {
                        k: round(sum(t for key, i, n, t in events if key == k))
                        for k, *_ in events
                    },
                )
                assert row["ids"] == refs()[profile]


if __name__ == "__main__":
    asyncio.run(main())
