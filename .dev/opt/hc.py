import statistics, time
import mlx.core as mx
from tests import test_qwen4_hc_fused as t

f = t.hc_fused
t.LOWRANK = 256
mx.random.seed(11)
original_down = f._down_rps
original_up = f._up_outputs
for bits in [6, 5]:
    layer = t._module(bits, True, 2048, 64, mx.float16)
    for m in [1, 2, 3, 4]:
        x = mx.random.normal((1, m, 8192)).astype(mx.float16)
        branch = mx.random.normal((1, m, 2048)).astype(mx.float16)
        gate = mx.random.uniform(shape=(1, m, 4)).astype(mx.float16)
        mx.eval(x, branch, gate)
        base = (original_down(m), original_up(m), 320)

        def run(mode, reps):
            f._down_rps = lambda rows: mode[0]
            f._up_outputs = lambda rows: mode[1]
            f._V2_UP_THREADS = mode[2]
            assert f._decode_v2(m, 4, 2048, 256, bits, True)
            out = [f.fused_forward(layer, x, (branch, gate)) for _ in range(reps)]
            assert out[-1] is not None
            mx.eval(out)
            return out[-1]

        modes = list(
            dict.fromkeys(
                [base]
                + [(r, base[1], 320) for r in [1, 2, 4]]
                + [(base[0], n, g) for n in (32, 64, 128) for g in (128, 256, 320, 512)]
            )
        )
        ref = run(base, 1)
        raw = {v: [] for v in modes}
        for v in modes:
            got = run(v, 1)
            assert all(
                mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
                for a, b in zip(got, ref)
            ), (bits, m, v)
        for rep in range(12):
            for v in modes[rep:] + modes[:rep]:
                start = time.perf_counter()
                run(v, 32)
                raw[v].append((time.perf_counter() - start) * 1e6 / 32)
        med = {k: round(statistics.median(v), 2) for k, v in raw.items()}
        print(
            bits,
            m,
            "base",
            base,
            med[base],
            "best",
            sorted(med.items(), key=lambda z: z[1])[:4],
            flush=True,
        )
        print("all", med)
