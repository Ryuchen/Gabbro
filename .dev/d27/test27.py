import mlx.core as mx
import pytest
from head27 import q, wide
from runtime27 import Refresh, install27, rd
from strategy import DeferSweep, bg

from omlx.patches import live_rows


@pytest.mark.parametrize("rows,live", [(2, 2), (3, 3), (4, 4), (4, 2)])
def test_bit_exact(rows, live):
    key1, key2 = mx.random.split(mx.random.key(42 + rows))
    w = mx.random.normal((1024, 2048), key=key1).astype(mx.float16)
    x = mx.random.normal((rows, 2048), key=key2).astype(mx.float16)
    packed = mx.quantize(w, bits=6, group_size=64)
    expected = mx.concatenate(
        [
            mx.quantized_matmul(x[j : j + 1], *packed, bits=6, group_size=64)
            for j in range(live)
        ]
    )
    with live_rows.window(mx.array([live]), rows):
        y = wide("wide")(
            inputs=[x, *packed],
            template=[
                ("T", mx.float16),
                ("K_SIZE", 2048),
                ("N_SIZE", 1024),
                ("ROWS", rows),
                ("RPS", 4),
            ],
            grid=(32, 2, 128),
            threadgroup=(32, 2, 1),
            output_shapes=[(rows, 1024)],
            output_dtypes=[mx.float16],
        )[0]
        assert mx.array_equal(y[:live].view(mx.uint16), expected.view(mx.uint16)).item()


def test_restore():
    prior = (q._plan, rd.routed_window, bg._DepthController)
    with pytest.raises(ValueError), install27("refresh"):
        raise ValueError
    assert prior == (q._plan, rd.routed_window, bg._DepthController)


def test_replay():
    trace = [
        (3, 2, 41.49, False, 3),
        (3, 2, 41.785, True, 2),
        (3, 0, 37.572, True, 1),
        (2, 2, 48.542, True, 0),
        (1, 1, 38.326, True, 0),
        (0, 0, 16.566, True, 0),
        (0, 0, 16.472, True, 3),
        (0, 0, 17.956, True, 3),
        (3, 3, 37.664, True, 3),
        (3, 1, 43.95, True, 3),
        (3, 3, 39.07, True, 3),
    ]
    ctrl = Refresh(3)
    for d, accepted, ms, timed, expected in trace[:-1]:
        ctrl.observe(d, accepted, ms, timed)
        assert ctrl.cur == expected and ctrl.pending is None
    d, accepted, ms, timed, expected = trace[-1]
    ctrl.observe(d, accepted, ms, timed)
    assert ctrl.cur == ctrl.pending == 2 and expected == 3
    ctrl.observe(2, 2, 30.1)
    assert ctrl.t[2] == pytest.approx(30.1)
    assert ctrl.refreshed == {2}


def test_recheck_baseline():
    c = Refresh(3)
    for d, t in [(3, 69), (2, 59), (1, 44), (0, 43), (0, 42), (0, 44)]:
        c.observe(d, 0, t)
    for t in (24, 27):
        c.observe(1, 1, t)
    c.observe(1, 1, 0, time_sample=False)
    assert c.pending is None
    c.observe(1, 1, 25)
    assert c.pending == c.cur == 0
    c.observe(0, 0, 18)
    assert c.t[0] == pytest.approx(18)
    for _ in range(5):
        c.observe(1, 1, 16)
    assert c.pending is None


def test_full_accept():
    a = DeferSweep(3)
    b = Refresh(3)
    for _ in range(31):
        for c in (a, b):
            c.observe(3, 3, 38)
        assert a.cur == b.cur == 3 and a.t == b.t


def test_no_false_refresh():
    c = Refresh(3)
    for d, t in [(3, 40), (2, 32), (1, 25), (0, 19), (0, 18), (0, 19)]:
        c.observe(d, 0, t)
    for t in (39, 40, 44, 31, 42):
        c.observe(3, 2, t)
    assert not c.refreshed and c.pending is None
