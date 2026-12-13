from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import pytest
from cost31 import Cost, control
from dynamic31 import Budget, HistoryHead, Reuse, vocab
from head30 import bg


def test_dynamic_width_and_recovery():
    b = Budget()
    r = Reuse()
    seq = [(0, 0), (9, 0), (9, 1), (9, 2), (9, 3), (9, 4), (12, 4)]
    history = [SimpleNamespace(accepts=a, rejects=j) for a, j in seq]
    assert [b.choose(x) for x in history] == [
        65536,
        32768,
        65536,
        65536,
        65536,
        98304,
        65536,
    ]
    assert [r.choose(x) for x in history] == [
        81920,
        65536,
        65536,
        81920,
        81920,
        0,
        81920,
    ]


@pytest.mark.parametrize("n", [32768, 65536, 81920, 98304])
def test_high_id_projection(n):
    mx.random.seed(n)
    w = mx.random.normal((100008, 64), dtype=mx.float16)
    q = mx.quantize(w, group_size=64, bits=6)
    head = SimpleNamespace(weight=q[0], scales=q[1], biases=q[2])
    h = w[100007].reshape(1, 1, -1)
    y = mx.quantized_matmul(h[:, 0], *q, transpose=True, group_size=64, bits=6)
    subset = HistoryHead(head, n, [n + 1, 100007, n + 1])
    assert subset.predict(h).item() == mx.argmax(y).item() == 100007
    assert mx.array_equal(
        subset.score(h[:, 0], subset.prefix).view(mx.uint16), y[:, :n].view(mx.uint16)
    ).item()


def test_refresh():
    b = Reuse()
    data = mx.random.normal((66000, 64), dtype=mx.float16)
    q = mx.quantize(data, group_size=64, bits=6)
    head = SimpleNamespace(weight=q[0], scales=q[1], biases=q[2])
    counts = Counter()
    for tokens in [[1] * 32, [1] * 64, [1] * 95 + [65999]]:
        s = b.projection(head, tokens, 65536, counts)
        assert s.count == int(len(tokens) == 96)
    assert counts["builds"] == 2
    assert s.predict(data[65999].reshape(1, 1, -1)).item() == 65999


def test_rejection_cost():
    c = Cost(3)
    for _ in range(5):
        c.observe(1, 1, 23)
        c.observe(3, 0, 38)
    assert c._score(1) > c._score(3)
    c.observe(1, 1, 500)
    c.observe(1, 1, 1000, False)
    assert 22 < c._t_est(1) < 24
    assert c._t_est(2) > 30


def test_depth_three_wins():
    c = Cost(3)
    for _ in range(10):
        c.observe(3, 3, 38)
    assert c._score(3) > c._score(1)
    assert c.cur == 3


def test_restore():
    prior = (
        bg._DepthController,
        bg._CoarseDraftHead.greedy_token,
        bg._run_verify_cycle_chain,
    )
    with pytest.raises(RuntimeError), control("combo"), vocab("reuse"):
        assert bg._run_verify_cycle_chain is prior[2]
        raise RuntimeError
    assert prior == (
        bg._DepthController,
        bg._CoarseDraftHead.greedy_token,
        bg._run_verify_cycle_chain,
    )
