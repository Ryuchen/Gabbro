import mlx.core as mx
import pytest
import _d8


def ids(tokens):
    return mx.array(tokens, dtype=mx.uint32)


def test_graph_rebind_after_original_eval():
    x, y = mx.array([3, 5, 7, 9]), mx.array([2, 4, 6, 8])
    a, b = mx.split(x + y, 2)
    ref = [b, a + b, a]
    graph = _d8.Graph([x, y], ref)
    mx.eval(ref)
    assert [z.tolist() for z in graph([2 * x, 3 * y])] == [[32, 42], [44, 64], [12, 22]]
    with pytest.raises(ValueError):
        graph([x, y[:2]])
    with pytest.raises(ValueError):
        graph([x, y.astype(mx.uint32)])
    with pytest.raises(ValueError):
        graph([x])


def test_graph_unused_dynamic_input():
    x, y = mx.array(3), mx.array(4)
    with pytest.raises(ValueError):
        _d8.Graph([x, y], [x + 1])


class Tiny:
    def __init__(self, stop=None):
        self.end = stop
        self.log = []
        self.inputs = []

    def forward(self, t):
        self.inputs.append(t.tolist()[0])
        logits = mx.eye(16)[t + 1] * 5
        return logits, mx.zeros((1, t.shape[1], 8)), len(self.inputs)

    def stop(self, t):
        return t == self.end

    def head(self, h, t, tokens, copied, accepted, k):
        assert t.tolist()[0] == tokens and h.shape[1] == len(tokens)
        return ids([tokens[-1] + 1, 8]), mx.array([[5.0, 1.0]])

    def commit(self, receipt, m, k):
        self.log.append((receipt, m, k))


@pytest.mark.parametrize(
    "budget,end,expected,accepted",
    [
        (1, None, [2], 0),
        (2, None, [2, 3], 1),
        (3, None, [2, 3, 4], 2),
        (5, 2, [2], 0),
        (5, 3, [2, 3], 1),
        (5, 4, [2, 3, 4], 2),
    ],
)
def test_stop_inside_block(budget, end, expected, accepted):
    b = Tiny(end)
    it = _d8.decode(b, ids([1]), ids([2, 3]), budget)
    packet = next(it)
    assert packet[-2] and [t for t, _, _ in packet[0]] == expected
    assert b.log == [(1, accepted, 2)]
    with pytest.raises(StopIteration):
        next(it)


def test_rejection_rollback_resume_logprobs():
    b = Tiny()
    it = _d8.decode(b, ids([1]), ids([8]), 5)
    result = []
    for j in range(3):
        packet = next(it)
        for t, lp, src in packet[0]:
            result.append((t, src))
            row = mx.eye(16)[t] * 5
            assert mx.array_equal(lp, row - mx.logsumexp(row, -1, keepdims=True)).item()
    assert result == [
        (2, "verify"),
        (3, "draft"),
        (4, "bonus"),
        (5, "draft"),
        (6, "bonus"),
    ]
    assert b.inputs == [[1, 8], [2, 3], [4, 5]]
    assert b.log == [(1, 0, 1), (2, 1, 1), (3, 1, 1)]


def test_copied_prefix_mismatch():
    class Copier(Tiny):
        def head(self, *args):
            return (ids([4, 8, 7]),)

    b = Copier()
    it = _d8.decode(b, ids([1]), ids([2]), 7)
    assert next(it)[4]
    pkt = next(it)
    assert pkt[3] and [item[0] for item in pkt[0]] == [4, 5]
    assert b.log == [(1, 1, 1), (2, 1, 3)]
    it.close()
    with pytest.raises(StopIteration):
        next(it)


def test_cancel_before_first_cycle():
    b = Tiny()
    it = _d8.decode(b, ids([1]), ids([2]), 7)
    it.close()
    it.close()
    with pytest.raises(StopIteration):
        next(it)
    assert b.inputs == []


def test_commit_failure_never_publishes_tokens():
    class Fail(Tiny):
        def commit(self, *args):
            raise ValueError("rollback failed")

    it = _d8.decode(Fail(), ids([1]), ids([2]), 2)
    with pytest.raises(ValueError, match="rollback failed"):
        next(it)
    it.close()


@pytest.mark.parametrize("n", [0, 16])
def test_bad_proposal(n):
    it = _d8.decode(Tiny(), ids([1]), ids([2] * n), 3)
    with pytest.raises(ValueError):
        next(it)
