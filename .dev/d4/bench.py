from tests.test_qwen35_moe_routed_decode import _block
from omlx.patches import qwen35_moe_routed_decode as rd
import mlx.core as mx
from unittest.mock import patch
from statistics import median
import time, sys, random


def setup():
    return _block(2048, 512, bits=3, top_k=8, experts=256, dtype=mx.float16)


def data(m, count=40):
    xs = []
    for j in range(count):
        x = mx.random.normal((m, 2048)).astype(mx.float16)
        h = mx.random.normal((m, 4609)).astype(mx.float16)
        i = mx.argsort(mx.random.uniform(shape=(m, 256)))[:, :8]
        s = mx.random.uniform(shape=(m, 8)).astype(mx.float16)
        xs.append((x, h, i, s))
    mx.eval(xs)
    return xs


def gate(p, args, r=2, g=2):
    x, h, i, s = args
    m = x.shape[0]
    tmpl = [(k, {"RPS": r, "NSG": g}.get(k, v)) for k, v in p.gate_up_template]
    return p.window_gate_up_kernel(
        inputs=[x, *p.gate_up_operands, i, *p.shared_gate_up_operands],
        template=tmpl + [("M", m)],
        grid=(32, g * (1 + 4608 // (r * g)) * m, 1),
        threadgroup=(32, g, 1),
        output_shapes=[(m, 4609)],
        output_dtypes=[mx.float16],
    )[0]


def down(p, args, r=4):
    x, h, i, s = args
    m = x.shape[0]
    return p.window_down_kernel(
        inputs=[h, *p.down_operands, *p.shared_down_operands, i, s],
        template=p.down_template + [("RPS", r), ("M", m)],
        grid=(32, 9 * 2048 // r * m, 1),
        threadgroup=(32, 9, 1),
        output_shapes=[(m, 2048)],
        output_dtypes=[mx.float16],
    )[0]


def measure(tag, xs, modes, rep=12):
    def run(mode):
        f = modes[mode]
        y = [f(a) for a in xs]
        mx.eval(y)
        return y

    ref = mx.stack(run(next(iter(modes)))).view(mx.uint16)
    for k in list(modes):
        z = mx.stack(run(k)).view(mx.uint16)
        neq = mx.sum(z != ref).item()
        if neq:
            print("DIFF", tag, k, neq)
            del modes[k]
    times = {k: [] for k in modes}
    order = list(modes)
    rand = random.Random(87)
    for j in range(rep):
        rand.shuffle(order)
        for k in order:
            t = time.perf_counter()
            run(k)
            times[k].append((time.perf_counter() - t) * 1e6 / len(xs))
    print(tag, "us", {k: round(median(v), 2) for k, v in times.items()})


if __name__ == "__main__":
    b = setup()
    p = rd._build_plan(b)
    print("plan", p.gate_up_template, p.down_template, p.topk_kernel)
    for m in (2, 3, 4, 1):
        xs = data(m)
        measure(
            ("gate", m),
            xs,
            {
                (r, g): lambda a, r=r, g=g: gate(p, a, r, g)
                for r in (2, 1, 4)
                for g in (2, 1, 4, 8)
            },
        )
        measure(
            ("down", m), xs, {r: lambda a, r=r: down(p, a, r) for r in (4, 1, 2, 8)}
        )
