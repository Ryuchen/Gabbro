import ctypes
import os
from pathlib import Path

import mlx.core as mx

d = Path(__file__).resolve().parents[1]
out = d / "results/d22"
lib = ctypes.CDLL(str(d / "gpu/times.dylib"))
lib.gpu_install()
mx.random.seed(39)
x = mx.random.normal((1, 16384, 2048), dtype=mx.float16)
for n in (1, 32, 64):
    w, s, b = mx.quantize(mx.random.normal((n, 2048), dtype=mx.float16), 64, 8)
    mx.eval(w, s, b, x)
    for m in (1024, 4096, 8191, 8192, 8193, 12288, 16383, 16384):
        lib.gpu_mark(n * 100000 + m)
        y = mx.quantized_matmul(
            x[:, :m], w, s, b, transpose=True, group_size=64, bits=8
        )
        mx.eval(y)
        lib.gpu_mark(0)
mx.synchronize()
assert lib.gpu_flush(os.fsencode(out / "dispatch.tsv")) == 0
