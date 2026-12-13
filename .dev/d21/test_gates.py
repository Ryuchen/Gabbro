from types import SimpleNamespace

import mlx.core as mx
import pytest
from gates import tiled


class Probe:
    def __call__(self, x):
        return x + x.shape[1]


def test_tiling_and_restoration():
    a, b, c, other = Probe(), Probe(), Probe(), Probe()
    layers = [
        SimpleNamespace(
            is_linear=True,
            linear_attn=SimpleNamespace(in_proj_a=a, in_proj_b=b),
            mlp=SimpleNamespace(shared_expert_gate=c),
        )
    ]
    x = mx.arange(16383, dtype=mx.int32).reshape(1, -1, 1)
    target = mx.concatenate([x[:, :8192] + 8192, x[:, 8192:] + 8191], axis=1)
    with tiled(layers):
        for gate in (a, b, c):
            assert mx.array_equal(gate(x), target).item()
            assert mx.array_equal(gate(x[:, :8192]), x[:, :8192] + 8192).item()
        assert mx.array_equal(other(x), x + 16383).item()
    assert mx.array_equal(c(x), x + 16383).item()
    with pytest.raises(RuntimeError), tiled(layers, "gdn"):
        assert mx.array_equal(a(x), target).item()
        assert mx.array_equal(c(x), x + 16383).item()
        raise RuntimeError
    assert mx.array_equal(a(x), x + 16383).item()
