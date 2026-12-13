import asyncio
import json
from unittest.mock import patch

import mlx.core as mx
from common import OUT, load
from engine import Trace, _run_single_test, first, ids, session

from omlx.patches.mlx_lm_mtp import batch_generator as bg


async def track(e, native, p, mode, limit):
    from mlx_vlm.models.qwen4_exp import language as lang

    native.select(e, mode)
    cls = native.layers.typ
    lookup = {
        id(block): i for i, block in enumerate(e._adapter._language_model.model.layers)
    }
    layer = cls.__call__
    verify = bg._run_verify_cycle_chain
    records = []
    steps = []

    def capture(block, h, *a, **kw):
        y = layer(block, h, *a, **kw)
        if id(block) in lookup and h.shape[1] <= 3 and kw.get("target_verify"):
            assert lookup[id(block)] == len(window)
            act = lang._hc_write(*y) if isinstance(y, tuple) else y
            window.append(act[0])
        return y

    window = []

    def cycle(b, s, **kw):
        window.clear()
        k = s.drafts.size
        verify(b, s, **kw)
        n = len(s.queue)
        assert len(window) == 40, (len(window), k)
        steps.append((k, n))
        acts = mx.stack(window, axis=1)[:n]
        mx.eval(acts)
        records.append(acts)

    t = Trace(e)
    with (
        patch.object(bg, "_run_verify_cycle_chain", cycle),
        patch.object(cls, "__call__", capture),
    ):
        await _run_single_test(t, p, limit, len(p))
    return t.ids, steps, mx.concatenate(records, axis=0)


async def main():
    async with session() as (e, native):
        p = ids(e, 512, "novel_en", 1)
        native.select(e, "one")
        await _run_single_test(Trace(e), p, 12, len(p))
        a, s, x = await track(e, native, p, "one", 112)
        b, t, y = await track(e, native, p, "two", 112)
        pos = first(a, b)
        assert (
            a
            == next(
                r["ids"]
                for r in load("serial", "d19")
                if r["trial"] == 1 and r["profile"] == "novel_en"
            )[: len(a)]
        )
        print("first", pos, "shapes", x.shape, y.shape, "cycles", s[:7], t[:7])
        length = min(len(a), pos - 1 if pos else len(a)) - 2
        diff = mx.abs(x[:length].astype(mx.float32) - y[:length].astype(mx.float32))
        table = mx.max(diff, axis=-1).tolist()
        print(
            [
                (i + 3, next(((j, v) for j, v in enumerate(row) if v), None), row[-1])
                for i, row in enumerate(table)
                if max(row)
            ][:12]
        )
        (OUT / "isolate-fixed.json").write_text(
            json.dumps(dict(first=pos, depth1=s, depth2=t, errors=table))
        )


if __name__ == "__main__":
    asyncio.run(main())
