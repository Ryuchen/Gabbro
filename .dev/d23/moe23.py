"""Profile actual sorted inputs on the engine thread. Do not retain any weights or activations."""

import asyncio
import importlib.util
import random
import statistics
import sys
import time
from unittest.mock import patch

from micro23 import D, mx, use_extension
from replay23 import replay


def preload():
    path = next((D / "lib/d23moe").glob("_ext*.so"))
    name = "omlx.custom_kernels.quant_matmul._ext"
    assert name not in sys.modules
    spec = importlib.util.spec_from_file_location(name, path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules[name] = ext
    spec.loader.exec_module(ext)
    from omlx.custom_kernels.quant_matmul import fast

    assert fast._ext is ext


BM = {1: 16, 2: 32, 3: 16, 4: 32, 5: 64, 6: 64}


async def main():
    preload()
    fast = use_extension()
    from common20 import measure, save
    from engine import session
    from measure23 import out, refs

    from omlx.patches import qwen35_moe_weighted_sum as mws

    rng = random.Random(23)
    old = mws._project_sorted
    async with session(stock=True) as (e, _):
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        await measure(e, "code_python", 0, 1024, 12)
        with (out / "moe.jsonl").open("x") as f:

            def project(proj, x, idx, blocks):
                nonlocal num
                if blocks is None or idx.size < 32768:
                    return old(proj, x, idx, blocks)
                layer = (num // 2) % 40
                num += 1
                if layer not in (0, 13, 26, 39):
                    return old(proj, x, idx, blocks)
                label = "gate_up" if proj.input_dims == 2048 else "down"
                assert blocks[2] == 2 and idx.size in (65536, 65528)
                mx.eval(x, idx, *blocks[:2])
                plan = {
                    bm: mws._build_mxfp4_blocks(idx, 256, bm) for bm in set(BM.values())
                }
                mx.eval(*plan.values())

                def apply(v):
                    return old(proj, x, idx, (*plan[BM[v]], v))

                ref = old(proj, x, idx, blocks)
                mx.eval(ref)
                times = {v: [] for v in BM}
                for v in BM:
                    y = apply(v)
                    assert mx.array_equal(
                        y.view(mx.uint8), ref.view(mx.uint8)
                    ).item(), (layer, label, v)
                order = list(BM)
                for _ in range(5):
                    rng.shuffle(order)
                    for v in order:
                        t = time.perf_counter()
                        y = apply(v)
                        mx.eval(y)
                        times[v].append(1000 * (time.perf_counter() - t))
                save(
                    f,
                    dict(
                        profile=profile,
                        layer=layer,
                        label=label,
                        routes=idx.size,
                        times=times,
                    ),
                )
                print(
                    layer,
                    label,
                    idx.size,
                    *(round(statistics.median(t), 2) for t in times.values()),
                )
                return ref

            for profile, j in [("novel_en", 2), ("code_python", 1)]:
                num = 0
                with (
                    patch.object(mws, "_project_sorted", project),
                    replay(fast) as real,
                ):
                    row = await measure(e, profile, j, 16384, 32)
                assert num == 160 and row["ids"] == refs()[profile]
                save(f, dict(**row, mode="audit_moe", real=real))


if __name__ == "__main__":
    asyncio.run(main())
