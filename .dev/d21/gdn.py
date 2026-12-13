import asyncio
import json
from contextlib import ExitStack
from unittest.mock import patch

import mlx.core as mx
from common20 import D, ids
from engine import session

out = D / "results/d21"


def compare(a, b):
    assert a.shape == b.shape
    d = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
    mask = mx.max(d.reshape(d.shape[1], -1), axis=1) != 0
    return dict(
        elements=mx.sum(d != 0).item(),
        max=mx.max(d).item(),
        first0=mx.argmax(mask).item() if mx.any(mask).item() else None,
    )


def analyze(lm, p):
    from mlx_vlm.models.qwen3_5 import language as lang

    from omlx.patches import qwen35_gdn_prework as pre

    block = lm.model.layers[0]
    g = block.linear_attn
    x = mx.array([p[:-1]])
    hidden = mx.tile(lm.model.embed_tokens(x), (1, 1, lm.model.args.hc_count))
    if "ple" in block:
        cache = lm.make_cache()[0]
        block.ple.ple_embedding.schedule_host_inputs(x, cache)
        hidden = hidden + block.ple(hidden, x, cache, None, target_verify=False)
    mixed, _, _ = block.attn_hyper_connection(hidden, target_verify=False, write=None)
    mx.eval(mixed)
    print(
        mixed.shape,
        mixed.dtype,
        pre._qwen4_prefill_eligible(g, mixed, None, lm.make_cache()[0]),
        "ple" in block,
        type(g.in_proj_qkv),
    )
    objs = {
        id(getattr(g, key)): key
        for key in (
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "in_proj_ba",
            "out_proj",
            "conv1d",
            "norm",
        )
        if hasattr(g, key)
    }
    data = {}

    def append(k, v):
        data.setdefault(k, []).append(v)

    def spy(orig):
        def fn(obj, x, *args, **kw):
            y = orig(obj, x, *args, **kw)
            if id(obj) in objs:
                k = objs[id(obj)]
                if k == "out_proj":
                    append("pre_out", x)
                append(k, y)
            return y

        return fn

    old = lang.gated_delta_update

    def update(*args, **kw):
        for k, a in zip("qkvab", args):
            append(k, a)
        y, st = old(*args, **kw)
        append("delta", y)
        return y, st

    result = {}
    with ExitStack() as stack:
        for cls in {type(getattr(g, k)) for k in objs.values()}:
            stack.enter_context(patch.object(cls, "__call__", spy(cls.__call__)))
        stack.enter_context(patch.object(lang, "gated_delta_update", update))
        for step in (8192, 16383, 4096, 16384):
            data.clear()
            cache = lm.make_cache()[0]
            pad = step == 16384
            m = mx.concatenate([mixed, mixed[:, -1:]], axis=1) if pad else mixed
            for i in range(0, m.shape[1], step):
                append(
                    "final",
                    g(mx.contiguous(m[:, i : i + step]), mask=None, cache=cache),
                )
            tensors = {
                k: mx.concatenate(v, axis=1)[:, :16383]
                for k, v in data.items()
                if k != "conv1d"
            }
            mx.eval(tensors)
            if step == 8192:
                ref = tensors
                print({k: v.shape for k, v in ref.items()})
                continue
            result[step] = {
                k: compare(ref[k], v) for k, v in tensors.items() if k in ref
            }
            print(step, result[step])
            (out / "gdn.json").write_text(json.dumps(result))


async def main():
    async with session(stock=True) as (e, _):
        p = ids(e, 16384, "novel_en", 2)
        await asyncio.get_running_loop().run_in_executor(
            e._engine._mlx_executor, analyze, e._adapter._language_model, p
        )


if __name__ == "__main__":
    asyncio.run(main())
