import asyncio
import json
from unittest.mock import patch

import mlx.core as mx
from common import OUT
from engine import Trace, _run_single_test, first, ids, session

from omlx.patches.mlx_lm_mtp import batch_generator as bg


async def track(e, native, p, mode, fuse):
    from mlx_vlm.models.qwen4_exp import language as lang

    native.select(e, mode)
    native.layers.select("plain")
    native.fusion.select(fuse)
    layers = e._adapter._language_model.model.layers
    target = layers[28]
    lin = target.linear_attn
    original = bg._run_verify_cycle_chain
    gate = type(lang._VERIFIER)._gated_delta
    calls = {}
    rows = []
    active = []
    start = 3
    states = {}

    def gated(v, g, x, mask, cache):
        if g is lin:
            active.append(x)
            calls[28] = cache
        y = gate(v, g, x, mask, cache)
        if g is lin:
            active.append(y)
            active.append(cache._speculation["records"][0][1][:, -x.shape[1] :])
        return y

    def cycle(b, s, **kw):
        nonlocal start
        active.clear()
        before = s.drafts.size
        original(b, s, **kw)
        n = len(s.queue)
        record = mx.concatenate([a[0, :n].reshape(n, -1) for a in active], axis=1)
        rows.append(record)
        key = start + n - 1
        st = calls[28]
        states[key] = (st[0], st[1], before, n)
        mx.eval(record, st[0], st[1])
        start += n

    t = Trace(e)
    with (
        patch.object(bg, "_run_verify_cycle_chain", cycle),
        patch.object(type(lang._VERIFIER), "_gated_delta", gated),
    ):
        await _run_single_test(t, p, 26, len(p))
    return t.ids, states, mx.concatenate(rows, axis=0)


async def main():
    async with session() as (e, native):
        p = ids(e, 512, "novel_en", 1)
        native.select(e, "one")
        await _run_single_test(Trace(e), p, 12, len(p))
        a, x, r = await track(e, native, p, "one", True)
        results = []
        for mode, fuse in [("one", False), ("two", False)]:
            b, y, s = await track(e, native, p, mode, fuse)
            print("tokens", mode, first(a, b), r.shape, s.shape)
            length = min(len(r), len(s))
            dif = mx.abs(r[:length] - s[:length])
            parts = mx.split(dif, [2048, 4096], axis=1)
            logs = mx.stack([mx.max(d, axis=1) for d in parts], axis=1).tolist()
            print(
                "layer28 input,output,conv",
                [(j + 3, v) for j, v in enumerate(logs) if any(v)][:3],
            )
            details = []
            for pos in sorted(x.keys() & y.keys()):
                conv, state = [mx.abs(x[pos][i] - y[pos][i]) for i in range(2)]
                result = dict(
                    pos=pos,
                    one=x[pos][2:],
                    other=y[pos][2:],
                    conv=mx.max(conv).item(),
                    state=mx.max(state).item(),
                    count=mx.sum(state != 0).item(),
                )
                print(result)
                details.append(result)
            results.append(dict(mode=mode, layer=logs, states=details))
        (OUT / "boundary-fixed.json").write_text(json.dumps(results))


if __name__ == "__main__":
    asyncio.run(main())
