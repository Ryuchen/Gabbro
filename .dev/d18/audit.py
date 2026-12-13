import asyncio
import json
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx
from cases import qa, questions
from core import OUT
from engine import first, session

from omlx.patches import qwen35_q4_mlp as mlp


def stats(y, ref):
    assert y.shape == ref.shape
    d = y.astype(mx.float32) - ref.astype(mx.float32)
    return mx.stack(
        [
            mx.max(mx.abs(d)),
            mx.sqrt(mx.mean(d * d)),
            mx.mean((y != ref).astype(mx.float32)),
            mx.sqrt(mx.mean(mx.square(ref.astype(mx.float32)))),
        ]
    )


def record(values):
    rows = mx.stack(list(values.values())).tolist()
    return {
        k: dict(zip(("max", "rms", "fraction", "ref_rms"), row, strict=True))
        for k, row in zip(values, rows, strict=True)
    }


def reference(g, x):
    return g.in_proj_qkv(x), g.in_proj_z(x), *g._project_gates(x)


class Layers:
    def __init__(self, e, native):
        self.native = native
        layers = e._adapter._language_model.model.layers
        self.all = {id(m): i for i, m in enumerate(layers)}
        self.linear = {
            id(m.linear_attn): i for i, m in enumerate(layers) if m.is_linear
        }
        self.hiddens = {}
        self.backend = mlp._LM_GDN_PREFILL_BACKEND
        self.rows = {}
        assert self.backend and len(self.linear) == 30

    def backend_for(self, g, x, verify):
        if self.mode == "gpu" or x.shape[1] < 2048 or verify:
            return None
        i = self.linear[id(g)]
        y = self.backend(g, x, verify)
        assert y is not None
        self.count += 1
        q, z, b, a = y
        if self.mode == "tri":
            return y
        if self.mode == "z_gpu":
            return q, g.in_proj_z(x), b, a
        if self.mode == "q_gpu":
            return g.in_proj_qkv(x), z, b, a
        r, t, v, u = reference(g, x)
        if self.mode == "gates_only":
            return r, t, b, a
        if self.mode == "ane_only":
            return r, mx.concatenate([z[:, :2048], t[:, 2048:]], axis=1), v, u
        if self.mode == "cpu_only":
            return (
                mx.concatenate(
                    [
                        mx.concatenate(
                            [q[:, :2048, :1024], r[:, :2048, 1024:]], axis=2
                        ),
                        r[:, 2048:],
                    ],
                    axis=1,
                ),
                t,
                v,
                u,
            )
        if self.mode == "audit":
            self.rows[i].update(
                record(
                    dict(
                        cpu=stats(q[:, :2048, :1024], r[:, :2048, :1024]),
                        gpu=stats(q[:, :2048, 1024:], r[:, :2048, 1024:]),
                        ane=stats(z[:, :2048], t[:, :2048]),
                        tail_q=stats(q[:, 2048:], r[:, 2048:]),
                        tail_z=stats(z[:, 2048:], t[:, 2048:]),
                        gate_b=stats(b, v),
                        gate_a=stats(a, u),
                    )
                )
            )
            return y
        if self.mode == "checked":
            parts = []
            for key, actual, expected in zip(
                ("q", "z", "b", "a"), y, (r, t, v, u), strict=True
            ):
                ok = mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8))
                self.checks.append((key, ok))
                parts.append(mx.where(ok, actual, expected))
            return tuple(parts)
        raise ValueError(self.mode)

    @contextmanager
    def use(self, mode):
        from mlx_vlm.models.qwen4_exp import language as lang

        self.mode = mode
        self.count = 0
        self.checks = []
        cls = self.native.layers.typ
        original = cls.__call__

        def capture(layer, h, *args, **kw):
            if id(layer) not in self.all or h.shape[1] < 2048:
                return original(layer, h, *args, **kw)
            i = self.all[id(layer)]
            if mode == "gpu":
                self.rows[i] = dict(layer=i, kind="GDN" if layer.is_linear else "QSA")
            y = original(layer, h, *args, **kw)
            actual = lang._hc_write(*y) if isinstance(y, tuple) else y
            mx.eval(actual)
            if mode == "gpu":
                self.hiddens[i] = actual
            else:
                self.rows[i].update(
                    record(
                        dict(
                            hidden=stats(actual, self.hiddens[i]),
                            last=stats(actual[:, -1], self.hiddens[i][:, -1]),
                        )
                    )
                )
            return y

        with (
            patch.object(mlp, "_LM_GDN_PREFILL_BACKEND", self.backend_for),
            patch.object(
                cls, "__call__", capture if mode in ("gpu", "audit") else original
            ),
        ):
            yield
        assert self.count == (0 if mode == "gpu" else 30), self.count
        if mode == "gpu":
            assert len(self.hiddens) == len(self.all), len(self.hiddens)
        if mode == "audit":
            assert all("hidden" in row for row in self.rows.values())
            self.hiddens.clear()


async def main():
    async with session() as (e, native):
        trace = Layers(e, native)
        with (OUT / "ablate.jsonl").open("x") as f:
            for name, m in (await questions()).items():
                for mode in (
                    "gpu",
                    "audit",
                    "z_gpu",
                    "q_gpu",
                    "ane_only",
                    "cpu_only",
                    "checked",
                ):
                    native.select(e, "one")
                    with trace.use(mode):
                        r = await qa(e, m)
                    if mode == "gpu":
                        base = r["ids"]
                    if mode == "audit":
                        (OUT / (name + "-layers.json")).write_text(
                            json.dumps(list(trace.rows.values()), allow_nan=False)
                        )
                    changed = Counter(k for k, ok in trace.checks if not ok.item())
                    pos = first(base, r["ids"])
                    print(name, mode, len(r["ids"]), r["ids"][:3], pos, changed)
                    print(
                        json.dumps(
                            dict(**r, case=name, mode=mode, changed=changed, first=pos)
                        ),
                        file=f,
                        flush=True,
                    )


if __name__ == "__main__":
    asyncio.run(main())
