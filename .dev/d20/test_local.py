import mlx.core as mx
import pytest
from control import PairedDepth
from moe import planes
from policy import prefill_step


def test_prefill():
    space = 3 * 2**30
    assert prefill_step(16383, 8192, space) == 16384
    assert prefill_step(16383, 8192, space - 1) == 8192
    assert prefill_step(8192, 8192, space) == 8192
    assert prefill_step(16385, 8192, space) == 8192


@pytest.mark.parametrize("width", [8, 16, 32])
def test_planes(width):
    data = mx.arange(48 * 9, dtype=mx.uint32).reshape(3, 3, 48) * mx.array(
        2654435761, dtype=mx.uint32
    )
    packed = planes(data, width)
    assert not mx.array_equal(packed, data).item()
    assert mx.array_equal(planes(packed, width, True), data).item()


def test_bad_tiles():
    with pytest.raises(ValueError):
        planes(mx.zeros((1, 47), dtype=mx.uint32), 8)


def test_warmup():
    seed = PairedDepth(2)
    seed.observe(2, 2, 100)
    ctrl = PairedDepth(2, seed=seed)
    ctrl.observe(2, 1, 1000, time_sample=False)
    for k, t in [(2, 25), (1, 20), (1, 18), (2, 23), (0, 14), (0, 13), (0, 15)]:
        assert ctrl.cur == k
        ctrl.observe(k, k, t)
    assert ctrl.t == {2: 24, 1: 19, 0: 13}
