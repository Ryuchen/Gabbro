from functools import cache

import mlx.core as mx

from omlx.patches import row_exact_qmv as r


@cache
def grouped(bits, qtile, ztile):
    header = ""
    for width in (bits, 8):
        header += (
            f"namespace w{width} {{\n"
            + r._header(width, 64, True, True)
            + "\n#undef ROW_EXACT_UNROLL\n}\n"
        )
    source = """
    const int tile = int(threadgroup_position_in_grid.z);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    """
    names = ["x"]
    ntiles = 0
    for i, (width, n, tile) in enumerate(
        [(bits, 8192, qtile), (8, 4096, ztile), (8, 64, ztile)]
    ):
        assert r.unrolled_tile_ok(width, tile, 2)
        assert not n % (tile * 2)
        names.extend([f"wgt{i}", f"sc{i}", f"bi{i}"])
        end = ntiles + n // (tile * 2)
        source += f"""
        if (tile < {end}) {{
            w{width}::row_exact_tile<T,2048,{n},2,{tile}>(
                x,wgt{i},sc{i},bi{i},y{i},tile-{ntiles},0,sg,sl);
            return;
        }}
        """
        ntiles = end
    k = mx.fast.metal_kernel(
        name=f"omlx_mixed_proj_{bits}_{qtile}_{ztile}",
        input_names=names,
        output_names=["y0", "y1", "y2"],
        header=header,
        source=source,
    )
    return k, dict(
        template=[("T", mx.float16)],
        grid=(32, 2, ntiles),
        threadgroup=(32, 2, 1),
        output_shapes=[(1, 2, n) for n in (8192, 4096, 64)],
        output_dtypes=[mx.float16] * 3,
    )


def make(weights, bits, qt, zt):
    kernel, kwargs = grouped(bits, qt, zt)
    flat = [t for w in weights for t in w]

    def run(x):
        return kernel(inputs=[x, *flat], **kwargs)

    return run
