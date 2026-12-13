import time, statistics
import mlx.core as mx
from omlx.utils.sampling import top_k_indices


def select(v, chunk=128):
    b = v.reshape(-1, v.shape[-1] // chunk, chunk)
    best = mx.sort(mx.argsort(-b.max(axis=-1), axis=-1)[:, :64], axis=-1)
    cand = mx.take_along_axis(b, best[:, :, None], axis=1)
    pick = mx.argsort(-cand.reshape(-1, 64 * chunk), axis=-1)[:, :64]
    base = mx.take_along_axis(best, pick // chunk, axis=-1)
    return (base * chunk + pick % chunk).astype(mx.uint32)


if __name__ == "__main__":
    mx.random.seed(345)
    for dtype in [mx.float16, mx.float32]:
        n = 248320
        xs = [mx.random.normal((1, n)).astype(dtype) for i in range(32)]
        xs += [
            mx.zeros((1, n), dtype=dtype),
            mx.full((1, n), -float("inf"), dtype=dtype),
            mx.random.randint(0, 5, (1, n)).astype(dtype),
        ]
        mx.eval(xs)
        opts = {
            "current": lambda v: top_k_indices(v.astype(mx.float32), 64),
            "sort": lambda v: mx.argsort(-v, axis=-1)[:, :64],
        }
        for c in [16, 32, 64, 128, 256, 512]:
            if n % c == 0:
                opts[c] = lambda v, c=c: select(v, c)

        def run(k):
            y = [opts[k](x) for x in xs]
            mx.eval(y)
            return y

        ref = mx.stack(run("current"))
        for k in opts:
            got = mx.stack(run(k))
            print(dtype, k, got.dtype, mx.sum(got != ref).item())
        raw = {k: [] for k in opts}
        for j in range(16):
            for k in list(opts)[:: 1 if j % 2 else -1]:
                t = time.perf_counter()
                run(k)
                raw[k].append(1e6 * (time.perf_counter() - t) / len(xs))
        print(dtype, {k: round(statistics.median(v), 2) for k, v in raw.items()})
