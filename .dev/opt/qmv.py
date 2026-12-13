from pathlib import Path
import re, statistics, time
import mlx.core as mx
from omlx.patches import qwen35_moe_routed_decode as rd


def variant(header, mode):
    if mode == "stock":
        return header
    start = header.index(
        "    for (int i = 0; i < (N / 8)", header.index("inline float qdot_n")
    )
    end = header.index("  } else if (BITS == 4)", start)
    body = header[start:end]
    if "half" in mode:
        body = re.sub(
            r"\(w\[(\d)\] & (0x[0-9a-f]+)\)", r"float(half(w[\1] & \2))", body
        )
    if "u16" in mode:
        body = re.sub(
            r"\(w\[(\d)\] & (0x[0-9a-f]+)\)", r"(ushort(w[\1]) & ushort(\2))", body
        )
    if "pair" in mode:
        body = body.replace(
            "      w += 3 * i;",
            """      const device ushort *words = (const device ushort*)w;
      const ushort first = words[0];
      const ushort middle = words[1];
      const ushort last = words[2];
      const uchar b0 = i == 0 ? uchar(first) : uchar(middle >> 8);
      const uchar b1 = i == 0 ? uchar(first >> 8) : uchar(last);
      const uchar b2 = i == 0 ? uchar(middle) : uchar(last >> 8);""",
        )
        for j in range(3):
            body = body.replace("w[" + str(j) + "]", "b" + str(j))
    if "packed" in mode:
        body = body.replace(
            "      w += 3 * i;",
            """      const uint bits = uint(w[3*i]) | (uint(w[3*i+1]) << 8) | (uint(w[3*i+2]) << 16);""",
        )
        body = re.sub(
            r"\(w\[(\d)\] & (0x[0-9a-f]+)\)",
            lambda m: (
                f"(bits & {hex(int(m[2], 16) << (8 * int(m[1])))}u) / {1 << (8 * int(m[1]))}.0f"
            ),
            body,
        )
    if "vec" in mode:
        body = body.replace(
            "      w += 3 * i;",
            """      w += 3 * i;
      const ushort4 m0=ushort4(w[0],w[0],w[0],w[1]) & ushort4(7,56,192,1);
      const ushort4 m1=ushort4(w[1],w[1],w[1],w[2]) & ushort4(14,112,128,3);
      const ushort2 m2=ushort2(w[2]) & ushort2(28,224);""",
        )
        it = iter(["m%d[%d]" % (i // 4, i % 4) for i in range(10)])
        body = re.sub(r"\(w\[\d\] & 0x[0-9a-f]+\)", lambda _: next(it), body)
    assert body != header[start:end]
    return header[:start] + body + header[end:]


if __name__ == "__main__":
    mx.random.seed(42)
    modes = ["stock", "half", "u16", "pair", "pairhalf", "packed", "vec"]
    for K, R in [(2048, 262144), (512, 524288)]:
        w = mx.random.randint(0, 256, (R, K * 3 // 8), dtype=mx.uint8)
        x = mx.random.normal((K,)).astype(mx.float16)
        scale = mx.random.uniform(shape=(R, K // 64)).astype(mx.float16)
        bias = mx.random.normal((R, K // 64)).astype(mx.float16)
        mx.eval(w, x, scale, bias)
        kernels = {}
        for mode in modes:
            h = variant(rd._format_header("probe", rd._Format(3, 64, True)), mode)
            src = """uint gid=thread_position_in_grid.x/32;
            uint lane=thread_index_in_simdgroup;
            uint row=gid*4;
            float acc[4];
            probe::qmv_rows<half,WIDTH,2,2>(weights,scales,biases,row,
                weights,scales,biases,row+2,input_vec,lane,acc);
            if(lane==0) for(int j=0;j<4;j++) result[gid*4+j]=acc[j];""".replace(
                "WIDTH", str(K)
            )
            kernels[mode] = mx.fast.metal_kernel(
                name="bench_" + mode + "_" + str(K),
                input_names=["weights", "scales", "biases", "input_vec"],
                output_names=["result"],
                source=src,
                header=h,
            )

        def run(mode):
            y = kernels[mode](
                inputs=[w, scale, bias, x],
                grid=(R * 8, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(R,)],
                output_dtypes=[mx.float32],
            )[0]
            mx.eval(y)
            return y

        ref = run("stock")
        raw = {k: [] for k in modes}
        for m in modes:
            print(
                K,
                m,
                "different",
                mx.sum(run(m).view(mx.uint32) != ref.view(mx.uint32)).item(),
            )
        for i in range(21):
            for m in modes[i % len(modes) :] + modes[: i % len(modes)]:
                t = time.perf_counter()
                run(m)
                raw[m].append((time.perf_counter() - t) * 1e3)
        print(K, {k: round(statistics.median(v), 4) for k, v in raw.items()})
