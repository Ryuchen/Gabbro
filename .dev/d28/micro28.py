import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from bench_resources import coverage, intervals, process_stats
from qsa28 import D, extension, mx


def micro():
    fast = extension()
    from measure23 import lib

    lib.gpu_install()
    mx.random.seed(42)
    rows = []
    for n, off in [
        (127, 0),
        (255, 1823),
        (1024, 3072),
        (1024, 7168),
        (1024, 15360),
        (1024, 31744),
    ]:
        q, k, v = [
            mx.random.normal((1, length, h, 256), dtype=mx.float16).transpose(
                0, 2, 1, 3
            )
            for h, length in [(16, n), (2, n + off), (2, n + off)]
        ]
        cnt = (mx.arange(n) + off + 1) // 4
        scores = mx.random.uniform(shape=(n, max((n + off) // 4, 512)))
        scores = mx.where(
            mx.arange(scores.shape[-1])[None, :] < cnt[:, None], scores, mx.array(2.0)
        )
        ids = mx.contiguous(
            mx.sort(mx.argsort(scores, axis=-1)[:, :512], axis=-1)[None, None].astype(
                mx.uint32
            )
        )
        mx.eval(q, k, v, ids)

        variants = (
            [65, 66, 67, 68] if sys.argv[1] == "shuffle" else [65, 69, 70, 71, 72, 73]
        )
        runs = {m: [] for m in variants}
        for i in range(1 + 2 * len(variants)):
            order = variants[i % len(variants) :] + variants[: i % len(variants)]
            for m in order:
                lib.gpu_mark(1)
                with process_stats() as metrics:
                    t = lib.gpu_now()
                    y = fast.sparse_gqa_attention(
                        q, k, v, ids, 256**-0.5, off, key_tile=m, dimension_tile=64
                    )
                    mx.eval(y)
                    end = lib.gpu_now()
                lib.gpu_mark(0)
                with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                    path = Path(tmp) / "gpu.tsv"
                    while pending := lib.gpu_flush(os.fsencode(path)):
                        assert pending > 0
                        time.sleep(0.001)
                    metrics["metal_ms"] = coverage(intervals(path), t, end)
                metrics["ms"] = (end - t) * 1000
                if i:
                    runs[m].append(metrics)
                elif m == 65:
                    ref = y
                else:
                    assert mx.array_equal(
                        y.view(mx.uint8), ref.view(mx.uint8)
                    ).item(), (m, n, off)
        print(
            n,
            off,
            *(round(statistics.median(r["ms"] for r in v), 3) for v in runs.values()),
        )
        rows.append(dict(n=n, offset=off, runs=runs))
    (
        D / "results/d28" / ("qsa.json" if sys.argv[1] == "shuffle" else "pack.json")
    ).write_text(json.dumps(rows))


if __name__ == "__main__":
    micro()
