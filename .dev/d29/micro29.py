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
    from gdn29 import kernels, launch
    from measure23 import lib

    lib.gpu_install()
    mx.random.seed(29)
    rng = random.Random(29)
    t = mx.float16

    def rand(*shape):
        return mx.random.normal(shape, dtype=t)

    with (D / "results/d29/gdn.jsonl").open("x") as f:
        for m in (511, 8191):
            for i in (0, 1):
                if i == 0:
                    args = [
                        rand(1, m, 8192),
                        rand(1, 3, 8192),
                        rand(8192, 4, 1),
                        mx.array(128**-0.5, dtype=t),
                        mx.array(1.0, dtype=t),
                        mx.array(m, dtype=mx.int32),
                    ]
                    tmpl = [
                        ("T", t),
                        ("HK", 16),
                        ("HV", 32),
                        ("DK", 128),
                        ("DV", 128),
                        ("NKEEP", 3),
                        ("C", 8192),
                        ("L2", 1),
                    ]
                    shapes = [
                        (1, m, 16, 128),
                        (1, m, 16, 128),
                        (1, m, 32, 128),
                        (1, 3, 8192),
                    ]
                else:
                    args = [
                        rand(1, m, 32, 128),
                        rand(1, m, 32, 128),
                        rand(128),
                        mx.array(1.0e-6, dtype=mx.float32),
                    ]
                    tmpl = [("T", t), ("HV", 32), ("DV", 128)]
                    shapes = [(1, m, 4096)]
                mx.eval(args)
                kw = dict(
                    inputs=args,
                    template=tmpl,
                    grid=(32, m, (64, 32)[i]),
                    threadgroup=(32, 1, 1),
                    output_shapes=shapes,
                    output_dtypes=[t] * len(shapes),
                )
                modes = ["base", "h1", "h2", "h4", "h8", "h16", "r4", "r8"]
                stats = {k: [] for k in modes}
                for j in range(10):
                    if j:
                        rng.shuffle(modes)
                    for key in modes:
                        func = kernels(key)[i]
                        lib.gpu_mark(1)
                        with process_stats() as metrics:
                            start = lib.gpu_now()
                            ys = launch(func, key, kw)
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
                            stats[key].append(metrics)
                        elif key == "base":
                            ref = ys
                        else:
                            assert all(
                                mx.array_equal(
                                    a.view(mx.uint16), b.view(mx.uint16)
                                ).item()
                                for a, b in zip(ref, ys)
                            ), (i, key, m)
                print(
                    m,
                    i,
                    {
                        k: round(median(r["metal_ms"] for r in v), 3)
                        for k, v in stats.items()
                    },
                )
                save(f, dict(m=m, i=i, stats=stats))


main()
