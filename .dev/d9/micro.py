import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def exercise(bits):
    import mlx.core as mx

    from omlx._torch_stub import install

    install()
    import projection

    from omlx.patches import row_exact_qmv as r

    mx.random.seed(42)
    weights = [
        mx.quantize(
            mx.random.normal((n, 2048), dtype=mx.float16), group_size=64, bits=w
        )
        for n, w in [(8192, bits), (4096, 8), (64, 8)]
    ]
    x = mx.random.normal((1, 2, 2048), dtype=mx.float16)
    mx.eval(weights, x)

    def split(q, z):
        ops = [
            r.rows_qmv(
                *args,
                b,
                64,
                "affine",
                mx.float16,
                lambda rows, t=t: (t, 2),
                unrolled=True,
            )
            for args, b, t in zip(weights, (bits, 8, 8), (q, z, z))
        ]
        return lambda x: [f(x) for f in ops]

    modes = {"base": split(1, 1)}
    for q, z in [
        (1, 1),
        (2, 2),
        (4, 4),
        (2, 1),
        (4, 2),
        (1, 2),
        (2, 4),
        (8, 8),
        (8, 4),
        (4, 8),
    ]:
        modes[f"join{q}{z}"] = projection.make(weights, bits, q, z)
        if q * z > 1:
            modes[f"split{q}{z}"] = split(q, z)
    ref = modes["base"](x)
    mx.eval(ref)
    for k, f in modes.items():
        out = f(x)
        assert all(
            mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
            for a, b in zip(ref, out, strict=True)
        ), k
    times = {k: [] for k in modes}
    rand = random.Random(42)
    for j in range(8):
        for k, f in rand.sample(list(modes.items()), len(modes)):
            t = time.perf_counter()
            y = [f(x) for _ in range(100)]
            mx.eval(y)
            if j:
                times[k].append((time.perf_counter() - t) * 1e4)
    print(bits, sorted((round(statistics.median(v), 2), k) for k, v in times.items()))


if __name__ == "__main__":
    for b in (5, 6):
        exercise(b)
