import statistics, time
import mlx.core as mx
from omlx.custom_kernels.quant_matmul import fast

mx.random.seed(455)
for bits, gs, k, n in [
    (5, 64, 2048, 8192),
    (8, 64, 2048, 4096),
    (8, 128, 2048, 512),
    (6, 64, 2048, 8192),
    (8, 64, 4096, 2048),
]:
    w, s, b = mx.quantize(
        mx.random.normal((n, k)).astype(mx.float16), group_size=gs, bits=bits
    )
    fn = getattr(fast, f"affine_q{bits}_qmm_t")

    def run(v):
        y = (
            mx.quantized_matmul(x, w, s, b, group_size=gs, bits=bits)
            if v == "mlx"
            else fn(x, w, s, b, v, gs)
        )
        mx.eval(y)
        return y

    for m in [2048, 8191]:
        x = mx.random.normal((1, m, k)).astype(mx.float16)
        mx.eval(w, s, b, x)
        variants = (
            ["mlx", 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            if m == 2048
            else list(dict.fromkeys(["mlx", 8] + best))
        )
        ref = run(8 if bits == 5 else "mlx")
        times = {v: [] for v in variants}
        for v in variants:
            y = run(v)
            if not mx.array_equal(y.view(mx.uint16), ref.view(mx.uint16)).item():
                print(
                    "diff",
                    bits,
                    gs,
                    k,
                    n,
                    m,
                    v,
                    round(mx.max(mx.abs(y - ref)).item(), 4),
                )
        for i in range(5):
            for v in variants[:: 1 if i % 2 else -1]:
                t = time.perf_counter()
                run(v)
                times[v].append(1000 * (time.perf_counter() - t))
        med = {k0: round(statistics.median(v), 3) for k0, v in times.items()}
        best = sorted(med, key=med.get)[:3]
        print("med", bits, gs, k, n, m, med, flush=True)
