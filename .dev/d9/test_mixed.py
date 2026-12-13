import mlx.core as mx
import pytest


@pytest.mark.parametrize("bits", [5, 6])
@pytest.mark.parametrize("seed", [2, 41, 113])
def test_mixed_verify_commit(bits, seed):
    from omlx._torch_stub import install

    install()
    import mixed
    import replay
    from mlx_vlm.models.cache import ArraysCache

    from omlx.patches import qwen35_gdn_prework as p
    from omlx.patches import qwen35_verify_qmm
    from tests import test_qwen35_gdn_prework as ref

    layer = ref._real_qwen4_decode_module(
        ((bits, 64),) + ((8, 64),) * 3, seed, mx.float16, 2048, 32
    )
    layer.out_proj = ref._random_projection(4096, 2048, 8, 64, mx.float16)
    layer.eval()
    mx.eval(layer.parameters())
    p.apply_qwen35_vlm_qk_norm_patch()
    p.apply_qwen35_gdn_prework_patch()
    qwen35_verify_qmm.apply_verify_qmm_patch()
    x, conv, state = ref._verify_inputs(2, seed + 7, mx.float16, 2048, 32)
    plan = mixed.build(layer)
    for keep in range(3):
        y, c, tx = ref._verify_block(layer, x, conv, state)
        d = ArraysCache(size=2)
        d[0], d[1] = conv, state
        ty = ref.start_speculative_cache([d], 2)
        z = replay.verify(layer, plan, x, d)
        if hasattr(d, "advance"):
            d.advance(2)
        assert mixed.compare(layer, y, c, z, d) > 0
        tx.commit([keep])
        ty.commit([keep])
        for i in [0, 1]:
            assert mx.array_equal(c[i].view(mx.uint8), d[i].view(mx.uint8)).item(), (
                keep,
                i,
            )
