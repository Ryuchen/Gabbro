import asyncio
import sys
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
from d11 import bench, hybrid

prepare, dispatch = hybrid.prepare, hybrid.dispatch
states = []


@contextmanager
def capture(*args):
    with prepare(*args) as plans:
        yield plans
    for module, _, s in plans.items:
        assert (
            s.bits == 8
            and s.qkv_outputs == 8192
            and s.z_outputs == 4096
            and not (s.b_outputs or s.a_outputs)
        )
        n = 1024
        w = mx.contiguous(
            mx.dequantize(
                s.weight[:n],
                s.scales[:n],
                s.biases[:n],
                bits=s.bits,
                group_size=s.group_size,
            )
        )
        assert w.dtype == mx.float16 and w.shape == (n, 2048)
        tri = replace(
            s,
            cpu_outputs=n,
            cpu_weight=w,
            weight=s.weight[n:],
            scales=s.scales[n:],
            biases=s.biases[n:],
        )
        mx.eval(w, tri.weight, tri.scales, tri.biases)
        states.append((module, s, tri))
    assert len(states) == 30


@contextmanager
def mode(name):
    from omlx.custom_kernels.quant_matmul import ane

    actual = ane.ane_cpu_fp16_affine_qmm_t
    bits = []

    def count(*args, **kwargs):
        bits.append(args[6])
        return actual(*args, **kwargs)

    for m, s, t in states:
        m._omlx_ane_gdn_state = t if name == "three" else s
    try:
        with (
            patch.object(ane, "ane_cpu_fp16_affine_qmm_t", count),
            dispatch("fused") as stats,
        ):
            yield stats
            stats["cpu_calls"] = len(bits)
            if name == "three":
                assert bits == [8] * 30
            else:
                assert not bits
    finally:
        for m, s, _ in states:
            m._omlx_ane_gdn_state = s


a = SimpleNamespace(
    kind="int8",
    tag=sys.argv[1],
    step=8192,
    tile=2048,
    share=0.25,
    profile="code_python",
    length=[2049],
    modes=["fused", "three"],
    tokens=16,
    reps=4,
)
with patch.object(hybrid, "prepare", capture), patch.object(hybrid, "dispatch", mode):
    asyncio.run(bench.main(a))
