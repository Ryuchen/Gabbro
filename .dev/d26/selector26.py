import json
import os
import tempfile
import time
from pathlib import Path
from statistics import median

from bench_resources import coverage, intervals, process_stats
from micro23 import D, mx, use_extension


def main():
    use_extension()
    from measure23 import lib

    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import qsa_fast as q
    from split26 import split

    lib.gpu_install()
    mx.random.seed(26)
    data = []
    for n in (8193, 16385):
        for m in (2, 3, 4):
            cases = [
                (
                    mx.random.normal((1, 4, m, 128)).astype(mx.float16),
                    mx.random.normal((1, (n + m) // 4, 128)).astype(mx.float16),
                )
                for _ in range(10)
            ]
            mx.eval(cases)
            for i in range(12):
                for enabled in [False, True] if i % 2 == 0 else [True, False]:
                    with split(enabled) as stats:
                        lib.gpu_mark(1)
                        with process_stats() as metrics:
                            start = lib.gpu_now()
                            outputs = [
                                q.decode_block_selection_scores_masks(
                                    x,
                                    k,
                                    head_dim=128,
                                    past_len=n,
                                    compress_ratio=4,
                                    block_topk=512,
                                )
                                for _ in range(10)
                                for x, k in cases
                            ]
                            assert all(y is not None for y in outputs)
                            mx.eval(outputs)
                            end = lib.gpu_now()
                        lib.gpu_mark(0)
                        if enabled:
                            assert stats["hits"] == 100
                    with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
                        path = Path(tmp) / "gpu.tsv"
                        while pending := lib.gpu_flush(os.fsencode(path)):
                            assert pending > 0
                            time.sleep(0.001)
                        metrics["metal_ms"] = coverage(intervals(path), start, end)
                    if i >= 2:
                        data.append(
                            dict(
                                n=n,
                                m=m,
                                i=i,
                                split=enabled,
                                us=(end - start) * 1e4,
                                **metrics,
                            )
                        )
            print(
                n,
                m,
                [
                    (
                        round(
                            median(
                                r["us"]
                                for r in data
                                if r["n"] == n and r["m"] == m and r["split"] == v
                            ),
                            2,
                        )
                    )
                    for v in (False, True)
                ],
            )
    (D / "results/d26/selector.json").write_text(json.dumps(data))


main()
