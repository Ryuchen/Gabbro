"""Check sorted projection tails and missing expert IDs with the private library."""

from gemm31 import preload, tiles
from qsa28 import mx


def main():
    preload()
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

    from omlx.patches import qwen35_moe_weighted_sum as mws

    mx.random.seed(31)
    sizes = [1, 31, 32, 33, 63, 64, 65]
    ids = [i for i, n in enumerate(sizes) for _ in range(n)]
    ids += [244] * (8192 - len(ids) - 1) + [255]
    idx = mx.array(ids, dtype=mx.uint32)
    plans = {bm: mws._build_mxfp4_blocks(idx, 256, bm) for bm in set(tiles.values())}
    for k, n in [(2048, 1024), (512, 2048)]:
        proj = QuantizedSwitchLinear(64, 32, 1, bias=False, bits=3)
        w = mx.random.normal((1, n, k), dtype=mx.float16)
        weights, scales, biases = mx.quantize(w, group_size=64, bits=3)
        proj.weight = mx.contiguous(mx.broadcast_to(weights, (256, *weights.shape[1:])))
        proj.scales = mx.contiguous(mx.broadcast_to(scales, (256, *scales.shape[1:])))
        proj.biases = biases + mx.arange(256, dtype=mx.float16)[:, None, None] / 256
        x = mx.random.normal((8192, 1, k), dtype=mx.float16)
        y = proj(x, idx, sorted_indices=True)
        for v, bm in tiles.items():
            z = mws._project_sorted(proj, x, idx, (*plans[bm], v))
            assert mx.array_equal(y.view(mx.uint16), z.view(mx.uint16)).item(), (k, v)
        print(k, n, "matches sorted gather", list(tiles))


if __name__ == "__main__":
    main()
