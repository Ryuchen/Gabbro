import json
import random
import sys
import time
from statistics import median

from d11.dual8 import expand
from d11.layer import D, mx, weights

from omlx._torch_stub import install


def backends():
    install()
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.patches import qwen35_ane_prefill as ap

    return ane, ap


ane, ap = backends()

mx.random.seed(123)
rng = random.Random(123)
g, _ = weights()
q, z, b, a = ap._gdn_linears(g)
print([(p.bits, p.weight.shape) for p in (q, z, b, a)])
assert q.weight.shape[0] == 8192 and z.weight.shape[0] == 4096
q.weight = expand(q.weight, q.scales, q.biases, q.bits, q.group_size)
q.bits = 8


def run(fns, rounds=15):
    times = {k: [] for k in fns}
    keys = list(fns)
    for i in range(rounds + 3):
        rng.shuffle(keys)
        for k in keys:
            start = time.perf_counter_ns()
            y = fns[k]()
            mx.eval(y)
            dt = (time.perf_counter_ns() - start) / 1e6
            if i >= 3:
                times[k].append(dt)
    return times


def error(ref, result):
    assert ref.shape == result.shape and mx.all(mx.isfinite(result)).item()
    r = ref.astype(mx.float32)
    return mx.sqrt(mx.sum((result.astype(mx.float32) - r) ** 2) / mx.sum(r**2)).item()


def compare(n, out):
    x = mx.random.normal((1, n, 2048), dtype=mx.float16)
    mx.eval(x)
    w = mx.contiguous(
        mx.dequantize(z.weight, z.scales, z.biases, bits=8, group_size=64)
    )
    dense = w.astype(mx.float32)
    mx.eval(w, dense)
    model = ane.ane_compile_linear(dense, max(n, 32))

    def npu():
        p = x[0] if n >= 32 else mx.pad(x[0], [(0, 32 - n), (0, 0)])
        return mx.contiguous(ane._ext.ane_planar(mx.contiguous(p.T), model).T[:n])[None]

    fns = {
        "gpu_q8": lambda: z(x),
        "ane_int8": npu,
        "cpu_fp16_mlx": lambda: mx.matmul(x, wt, stream=mx.cpu),
    }
    wt = mx.contiguous(w.T, stream=mx.cpu)
    mx.eval(wt)
    y = z(x)
    mx.eval(y)
    errors = {k: error(y, f()) for k, f in fns.items()}
    times = run(fns)
    assert not model.has_error()
    print("Z", n, {k: round(median(t), 4) for k, t in times.items()}, errors)
    print(
        json.dumps(dict(kind="Z", n=n, times_ms=times, rel_l2=errors)),
        file=out,
        flush=True,
    )


def split(n, out):
    x = mx.random.normal((1, n, 2048), dtype=mx.float16)
    mx.eval(x)

    def gpu():
        return tuple(p(x) for p in (q, z, b, a))

    ref = gpu()
    mx.eval(ref)
    fns = {"gpu": gpu}
    errors = {}
    counters = {}

    def invoke(cfg, state):
        g._omlx_ane_gdn_config = cfg
        g._omlx_ane_gdn_state = state
        y = ap._gdn_backend(g, x)
        assert y is not None
        return y

    for cols in (0, 256, 512, 1024, 2048):
        cfg = ap._AneGDNConfig(n, 0.5, 8, cpu_fraction=cols / 12288, cpu_threads=8)
        state = ap._compile_gdn(g, cfg)
        assert state.cpu_outputs == cols and state.bits == 8 and state.z_outputs == 4096
        key = "cpu_" + str(cols)
        fns[key] = lambda c=cfg, s=state: invoke(c, s)
        y = fns[key]()
        mx.eval(y)
        errors[key] = [error(a, b) for a, b in zip(ref, y, strict=True)]
        ap._raise_if_latched(state.model)
        assert ane.ane_profile_set_enabled(True)
        ane.ane_profile_reset()
        mx.eval(fns[key]())
        counts = ane.ane_profile_snapshot()["gdn"]
        ane.ane_profile_set_enabled(False)
        assert (
            counts["operations"] == 1
            and counts["ane0_eval_ns"] > 0
            and counts["gpu_qmm_ns"] > 0
        )
        assert (counts["cpu_matmul_ns"] > 0) == (cols > 0)
        counters[key] = counts
    times = run(fns)
    print("GDN", n, {k: round(median(t), 4) for k, t in times.items()}, errors)
    print(
        json.dumps(
            dict(kind="GDN", n=n, times_ms=times, rel_l2=errors, counts=counters)
        ),
        file=out,
        flush=True,
    )


with (D / f"results/d13/{sys.argv[1]}.jsonl").open("x") as out:
    for n in (4, 32, 256, 2048):
        compare(n, out)
    for n in (2048, 1024):
        split(n, out)
