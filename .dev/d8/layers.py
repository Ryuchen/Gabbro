from functools import partial
from collections import Counter
import mlx.core as mx
import _d8
from omlx.patches import qwen35_gdn_verify_fused as gdn
from omlx.patches import live_rows


def flatten(c, y):
    rec = c._speculation["records"]
    assert rec[0][0] == "window" and rec[0][2] == 3
    r = rec[1]
    core = [*y, c[0], c[1], rec[0][1]]
    if r[0] == "replay":
        assert getattr(c, "_omlx_gdn_pending", None) is None
        return core + list(r[2]), ("replay", r[4])
    assert r[0] == "deferred"
    f = r[4]
    proj = f.args[0]
    return core + (list(proj) if isinstance(proj, tuple) else [proj]), (
        "deferred",
        f.func,
        isinstance(proj, tuple),
        f.args[2:6],
        f.args[8:],
    )


def restore(c, rows, ys, meta):
    conv, start = c[0], c[1]
    c[0], c[1] = ys[3:5]
    c.record_speculative_window(0, ys[5], 3)
    if meta[0] == "replay":
        gdn.record_replay(c, 1, meta[1], start, tuple(ys[6:]), rows, c[1])
    else:
        _, fn, parts, left, right = meta
        proj = tuple(ys[6:]) if parts else ys[6]
        f = partial(fn, proj, conv, *left, start, c[1], *right)
        gdn.record_deferred_states(c, 1, start, c[1], rows, f)
    c.advance(rows)
    return tuple(ys[:3])


class Layers:
    def __init__(self, e, *, adapter=None, widths=(2,)):
        model = (e._adapter if adapter is None else adapter)._language_model.model
        self.typ = type(model.layers[0])
        self.orig = self.typ.__call__
        self.index = {id(l): i for i, l in enumerate(model.layers) if "ple" not in l}
        self.plans = {}
        self.count = Counter()
        self.checked = 0
        self.mode = "plain"

        def layer(l, h, ids, *a, **kw):
            i = self.index.get(id(l))
            if (
                i is None
                or not kw.get("target_verify")
                or h.shape[0] != 1
                or h.shape[1] not in widths
                or live_rows.active(h.shape[1])
            ):
                return self.orig(l, h, ids, *a, **kw)
            rows = h.shape[1]
            i = (i, rows)
            c = kw["cache"]
            if not l.is_linear:
                assert kw["attention_sink"] is None and kw["defer_write"]
                return self.attention(i, l, h, kw)
            assert (
                kw["mask"] is None
                and kw["attention_sink"] is None
                and kw["defer_write"]
                and c.lengths is None
            )
            args = [h, *(kw["write"] or ()), c[0], c[1]]
            plan = self.plans.get(i)
            if plan is not None and self.mode == "graph":
                self.count["reused"] += 1
                return restore(c, rows, plan[0](args), plan[1])
            y = self.orig(l, h, ids, *a, **kw)
            ref, meta = flatten(c, y)
            if plan is None:
                try:
                    g = _d8.Graph(args, ref)
                except ValueError as ex:
                    raise RuntimeError(f"layer {i} {meta[0]} {ex}") from ex
                self.count[meta[0]] += 1
                self.plans[i] = plan = (g, meta)
            if self.mode == "check":
                out = plan[0](args)
                if meta[0] == "deferred":
                    _, fn, parts, left, right = plan[1]
                    proj = tuple(out[6:]) if parts else out[6]
                    ref.append(c._speculation["records"][1][4](1))
                    out.append(fn(proj, args[-2], *left, args[-1], out[4], *right, 1))
                checks = [
                    mx.array_equal(x.view(mx.uint8), v.view(mx.uint8))
                    for x, v in zip(ref, out, strict=True)
                ]
                if not mx.all(mx.stack(checks)).item():
                    raise ValueError(
                        (
                            i,
                            [
                                (j, k.shape)
                                for j, k in enumerate(ref)
                                if not checks[j].item()
                            ],
                        )
                    )
                self.checked += sum(r.size for r in ref)
                self.count["verified"] += 1
            return y

        self.wrapper = layer

    def segment(self, key, args, func):
        plan = self.plans.get(key)
        if plan is not None and self.mode == "graph":
            self.count["segments"] += 1
            return tuple(plan[0](args))
        ref = func()
        if plan is None:
            self.plans[key] = plan = (_d8.Graph(args, ref), None)
        if self.mode == "check":
            out = plan[0](args)
            assert all(
                mx.array_equal(x.view(mx.uint8), v.view(mx.uint8)).item()
                for x, v in zip(ref, out, strict=True)
            )
            self.checked += sum(r.size for r in ref)
        return ref

    def attention(self, i, l, h, kw):
        from mlx_vlm.models.qwen4_exp import language as lang

        write = kw["write"]
        mixed, res, weights = self.segment(
            (i, 0),
            [h, *write],
            lambda: l["attn_hyper_connection"](h, target_verify=True, write=write),
        )
        b = l["self_attn"](
            mixed,
            mask=kw["mask"],
            cache=kw["cache"],
            position_ids=kw["position_ids"],
            target_verify=True,
        )

        def tail():
            x, y, z = l["mlp_hyper_connection"](
                res, target_verify=True, write=(b, weights)
            )
            return y, lang._VERIFIER._feed_forward(l["mlp"], x), z

        return self.segment((i, 1), [res, b, weights], tail)

    def select(self, mode):
        self.mode = mode
        self.count.clear()
        self.typ.__call__ = self.orig if mode == "plain" else self.wrapper

    def summary(self):
        return dict(
            self.count,
            plans=len(self.plans),
            nodes=sum(p[0].nodes for p in self.plans.values()),
            checked=self.checked,
        )
