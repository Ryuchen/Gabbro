from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx
from fast import fused
from metal import deq, run


def unpack(layer):
    if (layer.bits, layer.group_size, layer.mode, layer.scales.dtype) != (
        8,
        64,
        "affine",
        mx.float16,
    ) or "bias" in layer:
        raise ValueError(
            "Only affine 8-bit group-64 gates with FP16 scales are supported"
        )
    return deq((layer.weight, layer.scales, layer.biases))


def prepare(layers):
    if mx.device_info()["device_name"] != "Apple M1 Max":
        raise ValueError("M1 Max only")
    gdn = {}
    shared = {}
    for b in layers:
        if b.is_linear:
            g = b.linear_attn
            ab = mx.concatenate([unpack(g.in_proj_a), unpack(g.in_proj_b)], axis=0)
            assert ab.shape == (64, 2048)
            gdn[id(g)] = mx.contiguous(ab.T)
        s = b.mlp.shared_expert_gate
        sw = unpack(s)
        assert sw.shape == (1, 2048)
        shared[id(s)] = sw
    assert (len(gdn), len(shared)) == (30, 40)
    mx.eval(list(gdn.values()) + list(shared.values()))
    return gdn, shared


def eligible(x):
    return (
        x.ndim == 3
        and x.shape[0] == 1
        and x.shape[2] == 2048
        and 8192 < x.shape[1] <= 16384
        and x.dtype == mx.float16
    )


@contextmanager
def install(layers, packed):
    gdn, shared = packed
    gcls = type(layers[0].linear_attn)
    scls = type(layers[0].mlp.shared_expert_gate)
    old_ab = gcls._project_gates
    old_s = scls.__call__
    hits = []

    def ab(obj, x):
        if id(obj) in gdn and eligible(x):
            hits.append("ab")
            a, b = fused(x, gdn[id(obj)], 4, 4)
            return b, a
        return old_ab(obj, x)

    def single(obj, x, *args, **kw):
        if id(obj) in shared and eligible(x):
            hits.append("s")
            return run(x, shared[id(obj)], 2, 1, 1)
        return old_s(obj, x, *args, **kw)

    with (
        patch.object(gcls, "_project_gates", ab),
        patch.object(scls, "__call__", single),
    ):
        yield hits
