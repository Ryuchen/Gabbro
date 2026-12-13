import json
import random
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

D = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(D / "d9"), str(D.parent)]
if Path.home() != D / "home":
    raise SystemExit("Use .dev/run")


def bench(name, ops, ref):
    outputs = ref()
    mx.eval(outputs)
    for k, f in ops.items():
        out = f()
        assert all(
            mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
            for a, b in zip(outputs, out, strict=True)
        ), k
    times = {k: [] for k in ops}
    rand = random.Random(44)
    for j in range(13):
        for k, f in rand.sample(list(ops.items()), len(ops)):
            start = time.perf_counter()
            y = f()
            mx.eval(y)
            if j:
                times[k].append((time.perf_counter() - start) * 1e6 / 96)
    print(
        name,
        sorted((round(statistics.median(v), 2), k) for k, v in times.items()),
        flush=True,
    )
    return times


def routers():
    from router import make_router

    from omlx.patches import qwen35_moe_router as r

    kernel = make_router(r)
    dt = mx.float16
    items = [
        (
            mx.random.normal((256, 2048), dtype=dt) * 0.02,
            mx.random.normal((256, 2048), dtype=dt),
        )
        for _ in range(32)
    ]
    x = mx.random.normal((2, 2048), dtype=dt)
    mx.eval(x, items)
    plans = [(w, r.router_gemv(w), next_x) for w, next_x in items] * 3

    def chain(sg=0, rows=0):
        a = x
        keep = []
        for w, op, table in plans:
            ids, sc = kernel(a, w, sg, rows) if sg else r.softmax_topk_rows(op(a), 8)
            a = mx.take(table, ids[:, 0], axis=0)
            keep.extend((ids, sc))
        return keep

    ops = {
        f"{s}x{n}": lambda s=s, n=n: chain(s, n)
        for s in (8, 16, 32)
        for n in (1, 2, 4, 8)
    }
    ops["split"] = chain
    return bench("router", ops, chain)


def hyper(bits):
    from hyper import up_pair

    from tests import test_qwen4_hc_fused as test

    h = test.hc_fused
    test.LOWRANK = 256
    mods = [test._module(bits, hidden=2048, dtype=mx.float16) for _ in range(16)]
    x, b, g = [
        mx.random.normal((2, n), dtype=mx.float16) * 0.03 for n in (8192, 2048, 4)
    ]
    mx.eval(x, b, g)

    def chain(down, no, tgs, pair):
        h._down_rps = lambda rows: down
        h._up_outputs = lambda rows: no
        h._V2_UP_THREADS = tgs
        a, branch, gate = x, b, g
        keep = []
        for m in mods * 6:
            a, n, p = h._kernel_norm_down(
                m,
                a,
                (branch, gate),
                2,
                4,
                2048,
                256,
                mx.float16,
                m.input_mix_weight_down,
                m.block_inject_weight,
            )
            u = m.input_mix_weight_up
            branch, gate = (
                up_pair(n, p, u, no, tgs)
                if pair
                else h._kernel_up_mix(n, p, 2, 4, 2048, 256, mx.float16, u, True)
            )
            keep.extend((a, branch, gate))
        return keep

    cases = [
        (d, n, t, 1)
        for d in (2, 4)
        for n in ((32, 64) if bits == 6 else (32, 64, 128))
        for t in (128, 256, 512)
    ]
    cases.extend([(d, 128, t, 0) for d in (2, 4) for t in (128, 256, 320, 512)])
    return bench(
        f"hc{bits}",
        {"-".join(map(str, k)): lambda k=k: chain(*k) for k in cases},
        lambda: chain(2, 128, 320, 0),
    )


if __name__ == "__main__":
    from omlx._torch_stub import install

    install()
    mx.random.seed(42)
    for name, f in [
        ("router", routers),
        ("hc6", lambda: hyper(6)),
        ("hc5", lambda: hyper(5)),
    ]:
        data = f()
        (D / "results/d10" / f"{name}.json").write_text(json.dumps(data))
