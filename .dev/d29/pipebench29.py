import os
import random
import tempfile
import time
from pathlib import Path
from statistics import median

from bench_resources import coverage, intervals, process_stats
from qsa28 import D, extension, mx


def main():
    extension()
    from common20 import save
    from measure23 import lib
    from pipe29 import pipeline, run

    lib.gpu_install()
    mx.random.seed(29)
    rng = random.Random(29)
    t = mx.float16

    def rand(*shape):
        return mx.random.normal(shape, dtype=t)

    with (D / "results/d29/pipeline.jsonl").open("x") as f:
        for m in (511, 8191):
            args = [
                rand(1, m, 16, 128) * 0.09,
                rand(1, m, 16, 128) * 0.09,
                rand(1, m, 32, 128),
                mx.random.uniform(low=0.5, high=1, shape=(1, m, 32)),
                mx.sigmoid(rand(1, m, 32)).astype(mx.float32),
                mx.random.normal((1, 32, 128, 128)),
            ]
            mx.eval(args)
            kw = dict(
                inputs=args + [m],
                template=[
                    ("InT", t),
                    ("Dk", 128),
                    ("Dv", 128),
                    ("Hk", 16),
                    ("Hv", 32),
                ],
                output_shapes=[args[2].shape, args[5].shape],
                output_dtypes=[t, mx.float32],
            )
            modes = [
                "12x16",
                "4x16",
                "8x16",
                "16x16",
                "20x16",
                "24x16",
                "8x8",
                "12x8",
                "8x32",
                "12x32",
                "16x32",
                "4x8",
            ]
            stats = {k: dict(delta=None, measurements=[]) for k in modes}
            for j in range(8):
                if j:
                    rng.shuffle(modes)
                for key in modes:
                    if stats[key]["delta"]:
                        continue
                    a, b = map(int, key.split("x"))
                    fn = pipeline(a, b)
                    lib.gpu_mark(1)
                    with process_stats() as metrics:
                        start = lib.gpu_now()
                        ys = run(fn, a, b, kw)
                        mx.eval(ys)
                        end = lib.gpu_now()
                    lib.gpu_mark(0)
                    with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                        path = Path(tmp) / "gpu.tsv"
                        while pending := lib.gpu_flush(os.fsencode(path)):
                            assert pending > 0
                            time.sleep(0.001)
                        metrics["metal_ms"] = coverage(intervals(path), start, end)
                    if j:
                        metrics["ms"] = 1000 * (end - start)
                        stats[key]["measurements"].append(metrics)
                    else:
                        if key == "12x16":
                            ref = ys
                            assert all(mx.all(mx.isfinite(z)).item() for z in ref)
                        stats[key]["delta"] = sum(
                            mx.sum(x.view(mx.uint16) != y.view(mx.uint16)).item()
                            for x, y in zip(ref, ys)
                        )
            print(
                m,
                {
                    k: round(median(r["metal_ms"] for r in v["measurements"]), 3)
                    if not v["delta"]
                    else "diff"
                    for k, v in stats.items()
                },
            )
            save(f, dict(m=m, stats=stats))


main()
