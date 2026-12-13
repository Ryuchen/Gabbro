import time, statistics
import mlx.core as mx
from omlx.patches import row_exact_qmv as qmv

mx.random.seed(123)
for bits, k, n in [
    (5, 2048, 8192),
    (6, 2048, 8192),
    (8, 2048, 4096),
    (8, 4096, 2048),
    (6, 2048, 248320),
]:
    weights = mx.quantize(
        mx.random.normal((n, k)).astype(mx.float16), bits=bits, group_size=64
    )
    mx.eval(weights)
    for m in [8, 16]:
        count = 10 if n < 20000 else 1
        xs = [mx.random.normal((m, k)).astype(mx.float16) for i in range(count)]
        mx.eval(xs)
        ref = mx.stack(
            [
                mx.quantized_matmul(x[j : j + 1], *weights, bits=bits, group_size=64)[0]
                for x in xs
                for j in range(m)
            ]
        )
        mx.eval(ref)
        modes = {}
        for rp in (4, 2, 1):
            for g in (1, 2, 4, 8):
                if not qmv.unrolled_tile_ok(bits, rp, g):
                    continue
                mode = str(rp) + "x" + str(g)
                modes[mode] = qmv.rows_qmv(
                    *weights,
                    bits,
                    64,
                    "affine",
                    mx.float16,
                    lambda rows, rp=rp, g=g: (rp, g),
                    unrolled=g > 1,
                )

        def run(mode):
            out = [modes[mode](x) for x in xs]
            mx.eval(out)
            return out

        for mode in list(modes):
            y = mx.concatenate(run(mode))
            assert mx.array_equal(y.view(mx.uint16), ref.view(mx.uint16)).item(), (
                bits,
                k,
                n,
                m,
                mode,
            )
        times = {mode: [] for mode in modes}
        order = list(modes)
        for rep in range(12):
            for mode in order[rep % len(order) :] + order[: rep % len(order)]:
                t = time.perf_counter()
                run(mode)
                times[mode].append((time.perf_counter() - t) * 1e6 / count)
        print(
            bits, k, n, m, {k: round(statistics.median(v), 2) for k, v in times.items()}
        )
