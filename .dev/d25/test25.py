import pytest
from strategy import DeferSweep, bg, depth_strategy


def test_full_then_miss():
    c = DeferSweep(3)
    for _ in range(7):
        c.observe(3, 3, 33)
        assert c.cur == 3
    c.observe(3, 2, 34)
    assert c.deferred == 7
    assert c.cur == 2
    for v in [2, 1, 0, 0, 0]:
        assert c.cur == v
        c.observe(v, v, 16 + 6 * v)
    assert set(c.t) == {0, 1, 2, 3} and not c._warmup


def test_limit():
    c = DeferSweep(3)
    for _ in range(33):
        c.observe(3, 3, 30)
    assert c.cur == 2 and c.deferred == 32


def test_maintenance():
    c = DeferSweep(3)
    c.observe(3, 3, 0, time_sample=False)
    assert c.deferred == 0 and c.cur == 3 and not c.t
    c.observe(3, 3, 27)
    assert c.deferred == 1 and c.cur == 3 and c.t[3] == 27


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_same_on_early_miss(depth):
    c = DeferSweep(depth)
    ref = bg._DepthController(depth)
    for i in range(50):
        assert c.cur == ref.cur
        for ctrl in (c, ref):
            ctrl.observe(ctrl.cur, 0 if i % 2 == 0 else ctrl.cur, 10 + 6 * ctrl.cur)
    assert c.p == ref.p and c.t == ref.t and c.deferred == 0


def test_restore():
    old = bg._DepthController
    with pytest.raises(ValueError), depth_strategy(True):
        assert bg._DepthController is DeferSweep
        raise ValueError
    assert bg._DepthController is old
