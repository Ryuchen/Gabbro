import mlx.core as mx
import pytest
from split26 import split

from omlx.patches import live_rows
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


@pytest.fixture(scope="module")
def qsa():
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import qsa_fast

    return qsa_fast


@pytest.mark.parametrize(
    "past,rows,live",
    [(2052, 2, 1), (8192, 3, 2), (8193, 4, 4), (16000, 8, 3), (32000, 16, 5)],
)
def test_active(qsa, past, rows, live):
    key1, key2 = mx.random.split(mx.random.key(past))
    x = mx.random.normal((1, 4, rows, 128), key=key1).astype(mx.float16)
    k = mx.random.normal((1, (past + rows) // 4, 128), key=key2).astype(mx.float16)

    def run():
        y = qsa.decode_block_selection_scores_masks(
            x, k, head_dim=128, past_len=past, compress_ratio=4, block_topk=512
        )
        assert y is not None
        return y

    ref = run()
    with live_rows.window(mx.array([live]), rows), split() as stats:
        actual = run()
        assert mx.array_equal(actual[:live], ref[:live]).item()
        assert stats["hits"] == 1


def test_restore(qsa):
    table = qsa._DECODE_SELECT_KERNELS
    before = table.get("scores_mask_rows")
    with pytest.raises(RuntimeError), split():
        assert table.get("scores_mask_rows") is not before
        raise RuntimeError
    assert table.get("scores_mask_rows") is before


def test_outside(qsa):
    with split() as stats:
        x = mx.zeros((1, 4, 2, 128), dtype=mx.float16)
        k = mx.zeros((1, 128, 128), dtype=mx.float16)
        assert (
            qsa.decode_block_selection_scores_masks(
                x, k, head_dim=128, past_len=510, compress_ratio=4, block_topk=512
            )
            is None
        )
        assert not stats["hits"]


def test_repeat_after_miss():
    from control26 import RepeatCosts

    c = RepeatCosts(3)
    for depth, cost in [
        (3, 41),
        (2, 55),
        (1, 39),
        (1, 22),
        (2, 32),
        (0, 18),
        (0, 17),
        (0, 18),
    ]:
        assert c.cur == depth
        c.observe(depth, 0, cost)
    assert c.t == {1: 22, 2: 32, 3: 41, 0: 17}
    assert not c._warmup


def test_full_accept():
    from control26 import RepeatCosts

    c = RepeatCosts(3)
    for _ in range(28):
        c.observe(3, 3, 44)
        assert c.cur == 3
    assert c.deferred == 28
