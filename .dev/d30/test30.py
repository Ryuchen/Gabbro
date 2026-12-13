from types import SimpleNamespace

import mlx.core as mx
import pytest
from fuse30 import install_fused, rd
from head30 import Slice, active, bg, confident, extra_ids, install_head
from runtime27 import install27

from tests.test_qwen35_moe_routed_decode import _block


def test_bound_recent():
    history = list(range(66000, 69000)) + [70000, 70000, 1, -1, 248320]
    tail = extra_ids(history, 65536)
    assert len(tail) == 1024 and tail == sorted(set(tail))
    assert tail[0] == 67977 and tail[-1] == 70000


@pytest.mark.parametrize(
    "depth,accepted,rejects,ok",
    [
        (3, 2, 0, True),
        (3, 2, 1, False),
        (3, 1, 0, False),
        (2, 3, 0, False),
        (3, 0, 0, False),
    ],
)
def test_gate(depth, accepted, rejects, ok):
    state = SimpleNamespace(
        depth=depth,
        stats=SimpleNamespace(
            rejects=rejects, depth_accepted=[2, 2, accepted] if accepted else []
        ),
    )
    assert confident(state) == ok


def test_restore():
    old = (
        rd.routed_window,
        bg._CoarseDraftHead.greedy_token,
        bg._chain_next_drafts,
        bg._CoarseDraftHead.candidates,
        bg._run_verify_cycle_chain,
    )
    with pytest.raises(RuntimeError), install_fused(True), install_head("both"):
        assert (
            bg._CoarseDraftHead.candidates is old[3]
            and bg._run_verify_cycle_chain is old[4]
        )
        raise RuntimeError
    assert old == (
        rd.routed_window,
        bg._CoarseDraftHead.greedy_token,
        bg._chain_next_drafts,
        bg._CoarseDraftHead.candidates,
        bg._run_verify_cycle_chain,
    )
    assert active.get() is None


@pytest.mark.parametrize("extra", [[], [8200], [8200, 8201, 8202], [8201, 8200, 8201]])
def test_score_selection(extra):
    mx.random.seed(42)
    a = mx.random.normal((8208, 128), dtype=mx.float16)
    w = mx.quantize(a, group_size=64, bits=6)
    head = SimpleNamespace(weight=w[0], scales=w[1], biases=w[2])
    s = Slice(head, "h8", extra)
    h = a[8200].reshape(1, 1, -1)
    ids = mx.array(list(range(8192)) + sorted(set(extra)), dtype=mx.uint32)
    y = mx.quantized_matmul(h[:, 0], *w, transpose=True, group_size=64, bits=6)
    assert s.predict(h).item() == ids[mx.argmax(y[0, ids])].item()
    assert (s.predict(h).item() == 8200) == (8200 in extra)


@pytest.fixture(scope="module")
def plan():
    block = _block(2048, 512, top_k=8, experts=256, bits=3, dtype=mx.float16)
    p = rd.routed_decode_plan(block, mx.zeros((1, 2048), dtype=mx.float16))
    assert p is not None
    return p


@pytest.mark.parametrize(
    "m,live", [(2, 2), (2, 1), (3, 3), (3, 1), (4, 4), (4, 2), (4, 3)]
)
def test_live_moe(plan, m, live):
    mx.random.seed(m + live)
    x = mx.random.normal((m, 2048), dtype=mx.float16)
    indices = mx.stack(
        [mx.arange(248 - 4 * i, 256 - 4 * i, dtype=mx.uint32) for i in range(m)]
    )
    scores = mx.softmax(mx.random.normal((m, 8)), axis=-1).astype(mx.float16)
    with install27("refresh"), rd.live_rows.window(mx.array([live]), m):
        y = rd.routed_window(plan, x, indices, scores)
        with install_fused(True) as counts:
            z = rd.routed_window(plan, x, indices, scores)
    assert counts == {m: 1}
    assert mx.array_equal(y[:live].view(mx.uint16), z[:live].view(mx.uint16)).item()
