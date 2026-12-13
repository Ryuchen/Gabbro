import copy
from collections import Counter

import mlx.core as mx
import projection
import replay

from omlx.patches import qwen35_gdn_prework as p
from omlx.patches import qwen35_gdn_verify_fused as g


def project(layer, dtype, tile):
    op = p.rows_qmv(
        layer.weight,
        layer.scales,
        layer.biases,
        layer.bits,
        layer.group_size,
        layer.mode,
        dtype,
        tile,
        unrolled=True,
    )
    assert op is not None
    return op


def build(layer):
    assert p._qwen4_decode_static_check(layer)
    dt = layer.conv1d.weight.dtype
    assert [
        w.bits
        for w in (layer.in_proj_z, layer.in_proj_b, layer.in_proj_a, layer.out_proj)
    ] == [8] * 4
    linears = (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a)
    assert dt == mx.float16 and all(m.group_size == 64 for m in linears)
    assert (layer.hidden_size, layer.conv_dim, layer.value_dim, layer.num_v_heads) == (
        2048,
        8192,
        4096,
        32,
    )
    weights = [(m.weight, m.scales, m.biases) for m in linears[:2]]
    weights.append(
        tuple(
            mx.concatenate([m[name] for m in linears[2:]], axis=0)
            for name in ("weight", "scales", "biases")
        )
    )
    mx.eval(weights[-1])
    bits = layer.in_proj_qkv.bits
    parts = projection.make(weights, bits, 4 if bits == 5 else 8, 8)
    out = project(layer.out_proj, dt, p._qwen4_verify_out_tile_8bit)
    return (
        parts,
        out,
        layer.conv1d.weight,
        mx.array(layer.head_k_dim**-0.5, dtype=dt),
        layer.A_log,
        layer.dt_bias,
        layer.norm.weight,
        mx.array(layer.norm.eps, dtype=mx.float32),
        layer.num_k_heads,
        layer.num_v_heads,
        layer.head_k_dim,
        layer.head_v_dim,
        None,
        None,
    )


def compare(layer, y, c, z, d):
    r = c._speculation["records"]
    s = d._speculation["records"]
    assert (r[1][0], s[1][0]) == ("replay", "replay")
    _, start, rows, *_ = r[1]
    first = g.replay_state(layer, start, rows, mx.array([1], dtype=mx.int32))
    checks = dict(
        output=(y, z),
        conv=(c[0], d[0]),
        state=(c[1], d[1]),
        window=(r[0][1], s[0][1]),
        rollback=(
            first,
            g.replay_state(layer, s[1][1], s[1][2], mx.array([1], dtype=mx.int32)),
        ),
    )
    checks.update(zip("kvab", zip(rows, s[1][2], strict=True), strict=True))
    ok = []
    for a, b in checks.values():
        assert a.shape == b.shape and a.dtype == b.dtype
        ok.append(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)))
    if not mx.all(mx.stack(ok)).item():
        raise ValueError(
            {
                k: (a.shape, mx.sum(a != b).item(), mx.max(mx.abs(a - b)).item())
                for k, (a, b) in checks.items()
            }
        )
    return sum(a.size for a, b in checks.values())


class Fusion:
    def __init__(self, e):
        from mlx_vlm.models.qwen4_exp import language as lang

        self.typ = type(lang._VERIFIER)
        self.orig = self.typ._gated_delta
        self.i = {
            id(layer.linear_attn): i
            for i, layer in enumerate(e._adapter._language_model.model.layers)
            if layer.is_linear and layer.linear_attn.in_proj_qkv.bits in (5, 6)
        }
        assert len(self.i) == 23
        self.plans = {}
        self.count = Counter()

        def run(v, layer, inputs, mask, cache):
            i = self.i.get(id(layer))
            if i is None or inputs.shape[:2] != (1, 2):
                return self.orig(v, layer, inputs, mask, cache)
            assert (
                mask is None
                and cache.is_speculating
                and cache.lengths is None
                and p.is_row_exact_armed()
            )
            assert p._qwen4_verify_state_eligible(
                layer, inputs, cache, layer.conv1d.weight.dtype
            )
            if i not in self.plans:
                self.plans[i] = build(layer)
            if self.check:
                d = copy.copy(cache)
                d.cache = list(cache.cache)
                d._speculation = dict(
                    cache._speculation, records=dict(cache._speculation["records"])
                )
                y = self.orig(v, layer, inputs, mask, d)
            z = replay.verify(layer, self.plans[i], inputs, cache)
            if hasattr(cache, "advance"):
                cache.advance(2)
            if self.check:
                self.count["elements"] += compare(layer, y, d, z, cache)
                self.count["equal"] += 1
            self.count["fused"] += 1
            return z

        self.run = run

    def select(self, active, audit=False):
        self.check = audit
        self.count.clear()
        self.typ._gated_delta = self.run if active else self.orig
