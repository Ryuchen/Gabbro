"""Regression tests for the isolated Qwen4 hybrid launcher's W8 path."""

from dataclasses import dataclass
from types import SimpleNamespace

import mlx.core as mx
import pytest
from d11 import dual8

from omlx._torch_stub import install

install()


@pytest.mark.parametrize("bits", [5, 6, 8])
def test_expand(bits):
    mx.random.seed(42)
    values = mx.random.normal((16, 2048)).astype(mx.float16)
    w, s, b = mx.quantize(values, bits=bits, group_size=64)
    expanded = dual8.expand(w, s, b, bits, 64)
    assert expanded.shape == (16, 512)
    assert (expanded is w) == (bits == 8)
    for scales, biases in [(s, b), (mx.ones_like(s), mx.zeros_like(b))]:
        before = mx.dequantize(w, scales, biases, bits=bits, group_size=64)
        after = mx.dequantize(expanded, scales, biases, bits=8, group_size=64)
        assert mx.array_equal(before.view(mx.uint8), after.view(mx.uint8)).item()


def test_restore():
    @dataclass
    class State:
        weight: mx.array
        scales: mx.array
        biases: mx.array
        bits: int = 5
        group_size: int = 64
        cpu_outputs: int = 0
        model1: object = None

    state = State(*mx.quantize(mx.ones((8, 128), mx.float16), bits=5, group_size=64))
    module = SimpleNamespace(
        **{f"in_proj_{key}": SimpleNamespace(bits=8) for key in "zab"}
    )
    plans = dual8.ProjectionPlans()
    new = plans.convert(module, state)
    module._omlx_ane_gdn_state = new
    with pytest.raises(RuntimeError), plans.original():
        assert module._omlx_ane_gdn_state is state
        raise RuntimeError("interrupted baseline")
    assert module._omlx_ane_gdn_state is new
    assert plans.report() == dict(source={5: 1}, gpu_q8=1, extra_bytes=1024)
    module.in_proj_z.bits = 5
    with pytest.raises(ValueError):
        plans.convert(module, state)


def test_a8_group_scale():
    def sample(x, y):
        return mx.array(
            ([127, x, -x, 0] * 16 + [-254, y, -y, 0] * 16 + [0] * 128) * 32, mx.float16
        ).reshape(1, 4, 2048)

    out = dual8.activation(sample(1.75, 3.75))
    assert out.dtype == mx.float16
    assert mx.array_equal(out, sample(2, 4)).item()


@pytest.mark.parametrize("bits,group", [(4, 64), (6, 32), (5, 128)])
def test_bad_layout(bits, group):
    with pytest.raises(ValueError):
        dual8.expand(None, None, None, bits, group)
