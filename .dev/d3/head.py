import time, statistics
import mlx.core as mx
from omlx.patches import row_exact_qmv as qmv

mx.random.seed(123)
for bits, gs in [(3, 128), (6, 64)]:
    k, n = 2048, 248320
    weights = mx.quantize(
        mx.random.normal((n, k)).astype(mx.float16), bits=bits, group_size=gs
    )
    mx.eval(weights)

    def mlx(x):
        return mx.quantized_matmul(x, *weights, bits=bits, group_size=gs)

    for m in [1] if bits == 3 else [1, 2, 3, 4]:
        xs = [mx.random.normal((m, k)).astype(mx.float16) for i in range(5)]
        mx.eval(xs)
        ref = mx.stack([mlx(x[j : j + 1])[0] for x in xs for j in range(m)])
        mx.eval(ref)
        modes = {"mlx": mlx} if m == 1 else {}
        for r in [2, 4, 5, 8, 10, 16]:
            if n % (2 * r):
                continue
            for g in [2, 4] if m == 4 else [m]:
                if not qmv.unrolled_tile_ok(bits, r, g):
                    continue
                for u in (True, False):
                    name = str(r) + "x" + str(g) + ("u" if u else "r")
                    modes[name] = qmv.rows_qmv(
                        *weights,
                        bits,
                        gs,
                        "affine",
                        mx.float16,
                        lambda rows, r=r, g=g: (r, g),
                        unrolled=u,
                    )

        def run(mode):
            out = [modes[mode](x) for x in xs]
            mx.eval(out)
            return out

        for mode in list(modes):
            y = mx.concatenate(run(mode))
            assert mx.array_equal(y.view(mx.uint16), ref.view(mx.uint16)).item(), (
                m,
                mode,
            )
        times = {mode: [] for mode in modes}
        order = list(modes)
        for rep in range(14):
            for mode in order[rep % len(order) :] + order[: rep % len(order)]:
                t = time.perf_counter()
                run(mode)
                times[mode].append((time.perf_counter() - t) * 1e3 / len(xs))
        print(bits, m, {k: round(statistics.median(v), 3) for k, v in times.items()})
