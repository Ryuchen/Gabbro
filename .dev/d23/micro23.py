import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

D = Path(__file__).resolve().parents[1]
if Path.home() != D / "home":
    raise RuntimeError("Run via .dev/run")
sys.path[:0] = [str(D), str(D.parent)]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def use_extension():
    p = next((D / "lib/d23").glob("_ext*.so"))
    name = "omlx.custom_kernels.attention._ext"
    assert name not in sys.modules
    spec = importlib.util.spec_from_file_location(name, p)
    ext = importlib.util.module_from_spec(spec)
    sys.modules[name] = ext
    spec.loader.exec_module(ext)
    from omlx.custom_kernels.attention import fast

    assert fast._ext is ext
    return fast


def micro():
    fast = use_extension()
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
        times = {64: [], 65: []}
        for i in range(8):
            for m in (64, 65) if i % 2 == 0 else (65, 64):
                t = time.perf_counter()
                y = fast.sparse_gqa_attention(
                    q, k, v, ids, 256**-0.5, off, key_tile=m, dimension_tile=64
                )
                mx.eval(y)
                ms = (time.perf_counter() - t) * 1000
                if i:
                    times[m].append(ms)
                elif m == 64:
                    ref = y
                else:
                    assert mx.array_equal(y.view(mx.uint8), ref.view(mx.uint8)).item()
        print(
            n,
            off,
            *(round(statistics.median(v), 3) for v in times.values()),
            flush=True,
        )
        rows.append(dict(n=n, offset=off, times=times))
    (D / "results/d23/qsa.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    micro()
