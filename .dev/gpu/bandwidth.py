"""Diagnostic kernels only. The altered dot products do not produce valid inference."""

import ctypes
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from omlx.patches import qwen35_moe_routed_decode as rd

G = Path(__file__).resolve().parent
dst = G.parents[0] / "results/gpu/bandwidth.tsv"
assert not dst.exists()
lib = ctypes.CDLL(str(G / "times.dylib"))
lib.gpu_install()
mx.random.seed(123)
N = 2**27
x = mx.random.uniform(shape=(N,), dtype=mx.float32)
mx.eval(x)
cases = {}


def add(name, source, header, args, grid, tg, shape, dtype, traffic):
    kernel = mx.fast.metal_kernel(
        name="bench_" + name,
        input_names=list(args),
        output_names=["result"],
        source=source,
        header=header,
    )

    def call():
        return kernel(
            inputs=list(args.values()),
            grid=(grid, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[shape],
            output_dtypes=[dtype],
        )[0]

    cases[name] = (call, traffic)


add(
    "copy",
    """uint i=thread_position_in_grid.x; ((device float4*)result)[i]=((const device float4*)data)[i];""",
    "",
    dict(data=x),
    N // 4,
    256,
    (N,),
    mx.float32,
    2 * x.nbytes,
)
add(
    "read",
    """uint i=thread_position_in_grid.x;
float4 v=((const device float4*)data)[i];
float total=simd_sum(v.x+v.y+v.z+v.w);
if(thread_index_in_simdgroup==0) result[i/32]=total;""",
    "",
    dict(data=x),
    N // 4,
    256,
    (N // 128,),
    mx.float32,
    x.nbytes,
)
R = 256 * 1024
K = 2048
vec = mx.random.normal((K,)).astype(mx.float16)
scale = mx.full((R, K // 64), 0.015625, dtype=mx.float16)
bias = mx.full((R, K // 64), -0.0625, dtype=mx.float16)
w = mx.random.uniform(shape=(R, K // 16)).view(mx.uint32)
mx.eval(w, scale, bias, vec)
for case in ["q3", "nomask", "bytes", "q4"]:
    bits = 4 if case == "q4" else 3
    header = rd._format_header("probe", rd._Format(bits, 64, True))
    if case != "q3" and bits == 3:
        point = header.index("inline float qdot_n")
        begin = header.index("      accum += (w[0] & 0x07)", point)
        end = header.index("    }\n  } else if (BITS == 4)", begin)
        old = header[begin:end]
        if case == "nomask":
            body = re.sub(r"\((w\[\d\]) & 0x[0-9a-f]+\)", r"\1", old)
            assert body != old
        else:
            body = (
                "      accum += w[0]*x_thread[0]+w[1]*x_thread[3]+w[2]*x_thread[6];\n"
            )
        header = header[:begin] + body + header[end:]
    for hot in [False, True]:
        source = """uint gid=thread_position_in_grid.x/32;
        uint lane=thread_index_in_simdgroup;
        uint row=(gid % GROUPS)*4;
        float acc[4];
        probe::qmv_rows<half,2048,2,2>((const device uint8_t*)weights,scales,biases,row,
            (const device uint8_t*)weights,scales,biases,row+2,input_vec,lane,acc);
        if(lane==0) for(int j=0;j<4;j++) result[gid*4+j]=acc[j];""".replace(
            "GROUPS", str(256 if hot else R // 4)
        )
        add(
            case + ("_reuse" if hot else "_stream"),
            source,
            header,
            dict(weights=w, scales=scale, biases=bias, input_vec=vec),
            R * 8,
            64,
            (R,),
            mx.float32,
            R * K * (bits / 8 + 4 / 64),
        )
for key, (fn, _) in cases.items():
    y = fn()
    mx.eval(y)
    assert mx.all(mx.isfinite(y)).item()
    if key == "copy":
        assert mx.array_equal(y, x).item()
    if key == "q3_stream":
        ref = y[:1024]
        mx.eval(ref)
    if key == "q3_reuse":
        assert mx.array_equal(y[:1024], ref).item()
names = list(cases)
for j in range(15):
    keys = names[j % len(names) :] + names[: j % len(names)]
    for name in keys[:: 1 if j % 2 == 0 else -1]:
        fn, size = cases[name]
        lib.gpu_mark(names.index(name) + 1)
        y = fn()
        mx.eval(y)
        lib.gpu_mark(0)
mx.synchronize()
for _ in range(300):
    if not lib.gpu_flush(os.fsencode(dst)):
        break
    time.sleep(0.01)
times = defaultdict(list)
for row in dst.read_text().splitlines():
    k, c, s, e, label = row.split("\t")
    if "bench_" in label:
        times[names[int(k) - 1]].append(1000 * (float(e) - float(s)))
for name in names:
    vals = times[name]
    assert len(vals) == 15, (name, len(vals))
    med = statistics.median(vals)
    print(
        name,
        round(med, 4),
        "ms",
        round(cases[name][1] / 1e6 / med, 1),
        "logical GB/s",
        "min/max",
        round(min(vals), 3),
        round(max(vals), 3),
    )
