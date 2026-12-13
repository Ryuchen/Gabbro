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


def test_adaptive_depth_zero_copy_rejection_and_resume():
    class Adaptive(Tiny):
        def __init__(self):
            super().__init__()
            self.observed = []

        def verified(self):
            assert len(self.inputs) == len(self.log) + 1

        def record(self, copied, accepted, k):
            self.observed.append((copied, accepted, k))

        def head(self, h, t, tokens, copied, accepted, k):
            assert len(self.observed) == len(self.inputs)
            assert t.tolist()[0] == tokens
            return [(ids([]), False), (ids([6, 9]), True), (ids([8]), False)][
                len(self.log)
            ]

    b = Adaptive()
    it = _d8.adaptive(b, ids([1]), ids([2, 3, 10]), 8)
    packets = [next(it) for _ in range(4)]
    assert [t for packet in packets for t, _, _ in packet[0]] == list(range(2, 10))
    assert b.observed == [(False, 2, 3), (False, 0, 0), (True, 1, 2), (False, 1, 1)]
    assert b.log == [(1, 2, 3), (2, 0, 0), (3, 1, 2), (4, 1, 1)]
    with pytest.raises(StopIteration):
        next(it)


def test_adaptive_partial_stop_does_not_build_another_head():
    class Stop(Tiny):
        def verified(self):
            self.pending = True

        def record(self, copied, accepted, k):
            assert self.pending
            self.observed = (copied, accepted, k)

        def head(self, *args):
            pytest.fail("A stop token must end the current chain")

    backend = Stop(stop=3)
    it = _d8.adaptive(backend, ids([1]), ids([2, 3, 4]), 32)
    packet = next(it)
    assert packet[-2]
    assert [(t, source) for t, _, source in packet[0]] == [(2, "draft"), (3, "verify")]
    assert backend.observed == (False, 1, 3)
    assert backend.log == [(1, 1, 3)]
    it.close()


def test_adaptive_rejected_commit_has_no_visible_output():
    class Fail(Tiny):
        def verified(self):
            self.pending = True

        def record(self, copied, accepted, k):
            assert self.pending and not copied and accepted == k == 0

        def commit(self, *args):
            raise RuntimeError("no commit")

    it = _d8.adaptive(Fail(), ids([1]), ids([]), 1)
    with pytest.raises(RuntimeError, match="no commit"):
        next(it)
    with pytest.raises(StopIteration):
        next(it)
    it.close()


def test_missing_drafts_reach_original_error_handling(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "local/m1max")
    )
    from cycles import cycles

    def missing(batch, state, **kw):
        raise bg._MtpStepFallback("missing cycle inputs")

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", missing)
    with cycles(True) as counts:
        with pytest.raises(bg._MtpStepFallback, match="missing cycle inputs"):
            bg._run_verify_cycle_chain(None, SimpleNamespace(drafts=None))
    assert counts["cycles"] == 0
    assert bg._run_verify_cycle_chain is missing
