import json
import random
import sys
import time
from statistics import median

import mlx.core as mx
from fast import fused
from metal import deq, get, inputs, orig, out, run


def split(x, q):
    return mx.concatenate([orig(x[:, :8192], q), orig(x[:, 8192:], q)], axis=1)


def bench(transposed):
    data = inputs()
    rng = random.Random(22)
    result = {}
    for kind in ("ab",) if transposed else ("ab", "s"):
        cases = []
        for layer in ("0", "20", "38"):
            group = [get(data, layer + k) for k in kind]
            x = group[0][0]
            qs = [v[1] for v in group]
            w = mx.concatenate([deq(q) for q in qs], axis=0)
            if transposed:
                w = mx.contiguous(w.T)
            ref = mx.concatenate([v[2] for v in group], axis=-1)
            mx.eval(x, w, ref)
            cases.append((x, qs, w, ref))
        options = {
            "wide": lambda x, qs, w: [orig(x, q) for q in qs],
            "tiled": lambda x, qs, w: [split(x, q) for q in qs],
        }
        for r in (1, 2, 4, 8):
            for c in (1, 2, 4, 8) if kind == "ab" else (1,):
                if r * c <= 16:
                    options[f"{r}x{c}"] = lambda x, qs, w, r=r, c=c: (
                        fused(x, w, r, c) if transposed else [run(x, w, 2, r, c)]
                    )

        def batch(name, repeat, options=options, cases=cases):
            ys = [
                options[name](x, qs, w)
                for _ in range(repeat)
                for x, qs, w, _ref in cases
            ]
            mx.eval(ys)
            return ys

        stats = {}
        for name in options:
            vals = batch(name, 1)
            diff = [
                mx.sum(mx.concatenate(y, axis=-1) != case[-1]).item()
                for y, case in zip(vals, cases)
            ]
            print(kind, name, diff)
            stats[name] = {"diff": diff, "us": []}
        order = list(options)
        for _ in range(7):
            rng.shuffle(order)
            for name in order:
                start = time.perf_counter()
                batch(name, 3)
                stats[name]["us"].append(
                    round((time.perf_counter() - start) * 1e6 / 9, 2)
                )
        print(kind, sorted((median(s["us"]), k) for k, s in stats.items()))
        result[kind] = stats
        (out / ("fast.json" if transposed else "bench.json")).write_text(
            json.dumps(result)
        )


if __name__ == "__main__":
    bench(sys.argv[1:] == ["fast"])
