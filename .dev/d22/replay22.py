import json
import random
import time
from statistics import median

import mlx.core as mx
from bench22 import split
from fast import fused
from metal import deq, get, inputs, orig, out, run


def main():
    data = inputs()
    cases = []
    for layer in ("0", "20", "38"):
        x, qa, a = get(data, layer + "a")
        _, qb, b = get(data, layer + "b")
        y, qs, s = get(data, layer + "s")
        ab = mx.contiguous(mx.concatenate([deq(qa), deq(qb)], axis=0).T)
        sw = deq(qs)
        mx.eval(ab, sw)
        cases.append((x, qa, qb, ab, y, qs, sw, (a, b, s)))

    def forward(mode):
        vals = []
        for i in range(40):
            x, qa, qb, ab, y, qs, sw, _ = cases[i % 3]
            if mode == "metal":
                if i % 4 != 3:
                    vals.extend(fused(x, ab))
                vals.append(run(y, sw, 2, 1, 1))
            else:
                fn = orig if mode == "wide" else split
                if i % 4 != 3:
                    vals.extend([fn(x, qa), fn(x, qb)])
                vals.append(fn(y, qs))
        mx.eval(vals)
        return vals

    for x, _, _, ab, y, _, sw, refs in cases:
        got = [*fused(x, ab), run(y, sw, 2, 1, 1)]
        for actual, ref in zip(got, refs):
            assert mx.array_equal(actual.view(mx.uint16), ref.view(mx.uint16)).item()
    order = ["wide", "tiled", "metal"]
    for name in order:
        assert len(forward(name)) == 100
    rng = random.Random(222)
    times = {m: [] for m in order}
    for _ in range(15):
        rng.shuffle(order)
        for tag in order:
            t = time.perf_counter()
            forward(tag)
            times[tag].append(round(1e3 * (time.perf_counter() - t), 3))
    print({k: median(v) for k, v in times.items()})
    print("wins", sum(x < y for x, y in zip(times["metal"], times["tiled"])))
    (out / "replay.json").write_text(json.dumps(times))


if __name__ == "__main__":
    main()
