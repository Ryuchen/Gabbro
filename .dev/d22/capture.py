import asyncio
import json
from contextlib import ExitStack
from unittest.mock import patch

import mlx.core as mx
from common20 import D, measure
from engine import session

out = D / "results/d22"
tmp = D / "tmp/d22"


async def run():
    tmp.mkdir(exist_ok=True)
    async with session(stock=True) as (e, _):
        layers = e._adapter._language_model.model.layers
        idx = {}
        tensor = {}
        meta = {}
        for i in [0, 20, 38]:
            b = layers[i]
            for k, op in [
                ("a", b.linear_attn.in_proj_a),
                ("b", b.linear_attn.in_proj_b),
                ("s", b.mlp.shared_expert_gate),
            ]:
                name = f"{i}{k}"
                idx[id(op)] = (op, name)
                print(
                    name,
                    type(op),
                    op.bits,
                    op.group_size,
                    op.weight.shape,
                    op.scales.dtype,
                )
                assert (
                    op.bits == 8
                    and op.group_size == 64
                    and op.mode == "affine"
                    and "bias" not in op
                )
                for a in ("weight", "scales", "biases"):
                    tensor[name + a] = getattr(op, a)

        def spy(orig, cls):
            def call(obj, x, *args, **kw):
                y = orig(obj, x, *args, **kw)
                if type(obj) is cls and id(obj) in idx and x.shape[1] > 4096:
                    name = idx[id(obj)][1]
                    if name[-1] != "b":
                        meta.setdefault(name + "x", []).append(x)
                    meta.setdefault(name + "ref", []).append(y)
                return y

            return call

        with ExitStack() as stack:
            for cls in {type(mod) for mod, _ in idx.values()}:
                stack.enter_context(
                    patch.object(cls, "__call__", spy(cls.__call__, cls))
                )
            e._engine.engine.scheduler.config.prefill_step_size = 8192
            r = await measure(e, "novel_en", 2, 16384, 32)
        assert (
            r["ids"]
            == json.loads((D / "results/d21/ref.json").read_text())["result"]["ids"]
        )
        print("keys", list(meta), r["chunks"])
        assert len(meta) == 15

        def export():
            for k, v in meta.items():
                assert len(v) == 2
                tensor[k] = mx.concatenate(v, axis=1)
            mx.save_safetensors(str(tmp / "gates.safetensors"), tensor)

        await asyncio.get_running_loop().run_in_executor(
            e._engine._mlx_executor, export
        )
        (out / "capture.json").write_text(json.dumps(r))


if __name__ == "__main__":
    asyncio.run(run())
