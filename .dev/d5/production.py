from replay import get, runall
from omlx.patches import qwen35_moe_routed_decode as rd
import mlx.core as mx
from pathlib import Path
import json
from statistics import median
import random, time

verify_path = Path(".dev/results/d5/verify.json")
slot = "_omlx_routed_decode_plan"
base = []
alts = {}


def prepare():
    pass


def switch(e, routing):
    assert routing in ("base", "new")
    if not base:
        assert routing == "new"
        return
    for layer, p in zip(e._adapter._language_model.model.layers, alts[routing]):
        entry = layer.mlp.__dict__[slot]
        layer.mlp.__dict__[slot] = (*entry[:-1], p)


def validate():
    g = alts["new"][0].window_gate_up_kernel
    d = alts["new"][0].window_down_kernel
    w = {i: (p.gate_up_operands, p.shared_gate_up_operands) for i, p in enumerate(base)}
    times = {}
    for m in (2, 3, 4):
        dataset = get(m, range(40))
        scores = mx.concatenate(
            [
                mx.load(f".dev/tmp/d5/{pr}{m}.safetensors")["scores"]
                for pr in ("code_python", "novel_en")
            ]
        )
        ss = [scores[j] for j in range(len(dataset))]
        mx.eval(ss)
        ref = mx.stack([t[3] for t in dataset])

        def run(fn):
            return runall(w, dataset, m, fn)

        def reduce(pcs):
            result = [
                rd._window_down(pcs[i], x, ids, score)
                for (i, _, ids, x), score in zip(dataset, ss)
            ]
            mx.eval(result)
            return result

        plans = [p._replace(window_down_kernel=d) for p in base]
        stock = base[0].window_gate_up_kernel
        funcs = {
            "base": lambda: run(stock),
            "gate": lambda: run(g),
            "original": lambda: reduce(base),
            "down": lambda: reduce(plans),
        }
        y = mx.stack(funcs["original"]())
        for key, f in funcs.items():
            a = mx.stack(f())
            b = ref if key in ["base", "gate"] else y
            neq = mx.sum(a.view(mx.uint16) != b.view(mx.uint16)).item()
            print("match", m, key, neq, "of", a.size, flush=True)
            assert neq == 0 and a.shape == b.shape
        timings = {k: [] for k in funcs}
        rng = random.Random(855)
        order = list(funcs)
        for rep in range(10):
            rng.shuffle(order)
            for k in order:
                t = time.perf_counter()
                funcs[k]()
                timings[k].append(1e6 * (time.perf_counter() - t) / len(dataset))
        times[m] = timings
        print("us", m, {k: round(median(v), 2) for k, v in timings.items()}, flush=True)
    verify_path.write_text(json.dumps(times))


def audit(e, v):
    global base
    plans = [l.mlp.__dict__[slot][-1] for l in e._adapter._language_model.model.layers]
    assert len(plans) == 40 and all(p.topk_kernel is None for p in plans)
    if not base:
        fmt = rd._Format(3, 64, True)
        shared = rd._Format(8, 128, True)
        gate = rd._Format(8, 64, True)
        g = rd._gate_up_window_kernel(fmt, shared, gate)
        d = rd._down_window_kernel(fmt, shared)
        wide = fmt._replace(word_loads=True)
        for p in plans:
            assert p.window_gate_up_kernel is rd._gate_up_window_kernel(
                wide, shared, gate
            )
            assert p.window_down_kernel is rd._down_window_kernel(wide, shared)
        base = [
            p._replace(window_gate_up_kernel=g, window_down_kernel=d) for p in plans
        ]
        alts.update(base=base, new=plans)
        validate()
    assert all(p is q for p, q in zip(plans, alts[v.split("-")[0]]))
    print("audit", v, len(plans))
