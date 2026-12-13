import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mlx.core as mx
from hyper import up_pair


def bench(name, ops):
    ref = list(ops.values())[0]()
    mx.eval(ref)
    for k, f in ops.items():
        rr = f()
        assert all(
            mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
            for a, b in zip(rr, ref, strict=True)
        ), k
    times = {k: [] for k in ops}
    rand = random.Random(12)
    for i in range(10):
        for k, f in rand.sample(list(ops.items()), len(ops)):
            t = time.perf_counter()
            y = [f() for _ in range(128)]
            mx.eval(y)
            if i:
                times[k].append((time.perf_counter() - t) * 1e6 / 128)
    print(
        name,
        sorted((round(statistics.median(v), 2), k) for k, v in times.items()),
        flush=True,
    )


def run(bits):
    from tests import test_qwen4_hc_fused as test

    h = test.hc_fused
    test.LOWRANK = 256
    m = test._module(bits, hidden=2048, dtype=mx.float16)
    x, b, g = [mx.random.normal((2, n), dtype=mx.float16) for n in [8192, 2048, 4]]
    mx.eval(x, b, g)
    d = m.input_mix_weight_down
    u = m.input_mix_weight_up

    def down(n):
        h._down_rps = lambda rows: n
        return h._kernel_norm_down(
            m, x, (b, g), 2, 4, 2048, 256, mx.float16, d, m.block_inject_weight
        )

    bench(f"down{bits}", {str(n): lambda n=n: down(n) for n in [2, 1, 4]})
    _, norm, parts = down(2)
    mx.eval(norm, parts)

    def up(n, t):
        h._up_outputs = lambda rows: n
        h._V2_UP_THREADS = t
        return h._kernel_up_mix(norm, parts, 2, 4, 2048, 256, mx.float16, u, True)

    ops = {"base": lambda: up(128, 320)}
    for n in [32, 64, 128]:
        for t in (128, 256, 512):
            ops[f"s{n}_{t}"] = lambda n=n, t=t: up(n, t)
            if n <= 64 or bits == 5:
                ops[f"p{n}_{t}"] = lambda n=n, t=t: up_pair(norm, parts, u, n, t)
    bench(f"up{bits}", ops)


def linears(k, n):
    from omlx.patches import row_exact_qmv as r

    x = mx.random.normal((1, 2, k), dtype=mx.float16)
    w = mx.quantize(mx.random.normal((n, k), dtype=mx.float16), group_size=64, bits=8)
    mx.eval(w, x)

    def op(t):
        f = r.rows_qmv(*w, 8, 64, "affine", mx.float16, lambda rows: t, unrolled=True)
        return lambda: [f(x)]

    bench(f"{k}x{n}", {str((a, b)): op((a, b)) for a in [2, 1, 4, 8] for b in (2, 1)})


if __name__ == "__main__":
    from omlx._torch_stub import install

    install()
    mx.random.seed(42)
    for bits in (5, 6):
        run(bits)
    linears(4096, 2048)
    linears(2048, 12352)
