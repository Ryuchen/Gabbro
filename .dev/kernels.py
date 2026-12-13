import sys, time, statistics, hashlib
from pathlib import Path
import mlx.core as mx
from omlx.patches.moe_routes import sort_routes
from collections import defaultdict
import numpy as np

if "--lib" in sys.argv:
    import importlib.util

    p = next(Path(sys.argv[sys.argv.index("--lib") + 1]).rglob("_ext*.so"))
    spec = importlib.util.spec_from_file_location(
        "omlx.custom_kernels.attention._ext", p
    )
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    print("using", ext.__file__)
    sys.modules[spec.name] = ext
from omlx.custom_kernels.attention import fast

mx.random.seed(404)


def bench(name, cases, n=5):
    raw = defaultdict(list)
    ref = None
    for i in range(n + 1):
        for tag in list(cases)[:: 1 if i % 2 == 0 else -1]:
            t = time.perf_counter()
            out = cases[tag]()
            mx.eval(out)
            dt = (time.perf_counter() - t) * 1000
            if i:
                raw[tag].append(dt)
            else:
                if ref is None:
                    ref = out
                eq = bool(mx.array_equal(out, ref).item())
                err = mx.max(mx.abs(out - ref)).item() if not eq else 0
                print(
                    name,
                    tag,
                    "exact",
                    eq,
                    "error",
                    err,
                    "hash",
                    hashlib.sha256(
                        np.asarray(out.view(mx.uint16)).tobytes()
                    ).hexdigest()[:20],
                )
            del out
    for k, v in raw.items():
        print(name, k, "ms", round(statistics.median(v), 3), [round(x, 2) for x in v])


def qsa(q_len, off, h):
    q, k, v = [
        mx.random.normal(shape).astype(mx.float16)
        for shape in [(1, h, q_len, 256)] + [(1, 2, q_len + off, 256)] * 2
    ]
    base = mx.maximum((mx.arange(q_len) + off + 1) // 4 - 512, 0)
    ids = mx.contiguous((base[:, None] + mx.arange(512))[None, None].astype(mx.uint32))
    mx.eval(q, k, v, ids)
    bench(
        f"qsa-{h}-{q_len}-{off}",
        {
            "native": lambda: fast.sparse_gqa_attention(
                q, k, v, ids, 256**-0.5, off, key_tile=64, dimension_tile=64
            )
        },
        7,
    )


def moe(n):
    x = mx.random.normal((n, 1, 2048)).astype(mx.float16)
    ids = mx.argsort(mx.random.uniform(shape=(n, 256)), axis=-1)[:, :8]
    a, rows, expert, inv = sort_routes(x, ids)
    w = mx.random.normal((256, 1024, 2048)).astype(mx.float16) * 0.02
    weights, scales, biases = mx.quantize(w, group_size=64, bits=3)
    mx.eval(a, rows, expert, weights, scales, biases)
    del w

    def call(x, lhs=None, sorted=True):
        return mx.gather_qmm(
            x,
            weights,
            scales,
            biases,
            lhs_indices=lhs,
            rhs_indices=expert,
            transpose=True,
            group_size=64,
            bits=3,
            sorted_indices=sorted,
        )

    from omlx.patches.deepseek_v4.switch_layers import _build_mxfp4_blocks
    from omlx.custom_kernels.quant_matmul import fast as quant

    def native(bm):
        meta, count = _build_mxfp4_blocks(expert, 256, bm)
        return quant.affine_gather_qmm_blocks(
            a[rows], weights, scales, biases, meta, count, 64, 3, bm // 16
        )

    bench(
        f"moe-{n}",
        {
            "stock": lambda: call(a[rows]),
            "indirect": lambda: call(a, rows),
            "block16": lambda: native(16),
            "block32": lambda: native(32),
        },
        3,
    )


if "qsa" in sys.argv:
    for size, off, h in [(2048, 0, 16), (4096, 0, 16), (4096, 4096, 16), (2051, 0, 24)]:
        qsa(size, off, h)
if "moe" in sys.argv:
    for n in (1024, 4096):
        moe(n)
