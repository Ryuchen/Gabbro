"""Generate private FP16 x affine-Q3 GEMM for sorted Qwen4 routes."""

import shlex
import subprocess
from pathlib import Path

d = Path(__file__).resolve().parents[1]
assert Path.home() == d / "home"
src = d.parent / "omlx/custom_kernels/quant_matmul/csrc"
dst = d / "lib/d31"
dst.mkdir(exist_ok=True)
b = next(
    Path("build").glob("temp*/omlx.custom_kernels.quant_matmul.*/build-default")
).resolve()
cfg = b / "CMakeFiles/mlx_extension.dir"
cpp = src / "gather_qmm.cpp"
tiles = {
    31: (32, 32, 32, 1, 2),
    32: (32, 32, 64, 1, 2),
    33: (32, 64, 32, 2, 2),
    34: (32, 64, 64, 2, 2),
    35: (64, 32, 32, 2, 2),
    36: (64, 64, 32, 2, 2),
}
code = cpp.read_text()
marker = code.index("    default: {", code.index("switch (variant)"))
extra = "".join(
    f"    case {v}: return {{{','.join(map(str, t))}}};\n" for v, t in tiles.items()
)
code = code[:marker] + extra + code[marker:]
marker = code.index(
    "    auto lib = d.get_library", code.index('"deepseek_affine_gather_blocks_rhs_"')
)
code = (
    code[:marker]
    + """    if(variant_>=31){
      if(x.dtype()!=float16 || group_size_!=64 || bits_!=3 ||
         !((K==2048 && N==1024) || (K==512 && N==2048)))
        throw std::invalid_argument("D31 requires Qwen4 Q3 projections");
      kname = "d31_q3_" + std::to_string(variant_);
    }
"""
    + code[marker:]
)
(dst / cpp.name).write_text(code)
metal = src / "gather_qmm.metal"
s = metal.read_text()
loader = s[
    s.rindex("template <", 0, s.index("struct DeepseekAffineBlockLoader")) : s.index(
        "template <", s.index("struct DeepseekAffineBlockLoader")
    )
]
loader = (
    loader[: loader.index("  void load_unsafe")]
    + """
  void load_unsafe() const {
    static_assert(bits==3 && group_size==64 && BCOLS_PACKED*BROWS>=tgp_size);
    const half4 scales4(*scales);
    const half4 biases4(*biases);
    #pragma clang loop unroll(full)
    for (short i=0; i<n_reads; ++i) {
      const auto bytes=*((const device packed_uchar3*)(src+3*i));
      const uint v=uint(bytes.x)|(uint(bytes.y)<<8)|(uint(bytes.z)<<16);
      const ushort4 lo=(ushort4(ushort(v))>>ushort4(0,3,6,9))&ushort4(7);
      const ushort4 hi=(ushort4(ushort(v>>12))>>ushort4(0,3,6,9))&ushort4(7);
      threadgroup half4* dest=(threadgroup half4*)(dst+8*i);
      dest[0]=half4(lo)*scales4+biases4;
      dest[1]=half4(hi)*scales4+biases4;
    }
  }
  void load_safe(short2) const {load_unsafe();}
"""
    + loader[loader.index("  void next()") :]
)
kernel = s[
    s.rindex(
        "template <", 0, s.index("[[kernel]] void deepseek_affine_gather_blocks_rhs")
    ) : s.index("#define instantiate_deepseek_affine_blocks")
]
kernel = (
    kernel[: kernel.index("  if (rows == BM")]
    + """
  if(rows==BM){
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    mma_op.store_result(yl,N);
  }else{
    gemm_loop_unaligned<false,true,true>(Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, BN, BK);
    mma_op.store_result_slice(yl,N,short2(0,0),short2(BN,tgp_bm));
  }
}
"""
)
kernel = (
    kernel[: kernel.index("  const short tgp_bn")]
    + """  const int K_it=K/BK;
"""
    + kernel[kernel.index("  const int K_w") :]
)
new = (
    (loader + kernel)
    .replace("DeepseekAffineBlockLoader", "Qwen4Q3Loader")
    .replace("deepseek_affine_gather_blocks_rhs", "qwen4_q3_gemm")
)
new += "".join(
    f'\ninstantiate_kernel("d31_q3_{v}",qwen4_q3_gemm,float16_t,{",".join(map(str, t))},64,3);'
    for v, t in tiles.items()
)
(dst / metal.name).write_text(s + "\n" + new + "\n")
cmds = [
    shlex.split(line)
    for line in (b / "CMakeFiles/mlx_extension_metallib_0.dir/build.make")
    .read_text()
    .splitlines()
    if "xcrun" in line and "gather_qmm" in line
]
comp = next(c for c in cmds if "-c" in c)
link = next(c for c in cmds if "-c" not in c)
air = dst / "moe.air"
subprocess.run(
    comp[: comp.index("-MMD")] + ["-c", str(dst / metal.name), "-o", str(air)],
    check=True,
)
link[link.index(comp[-1])] = str(air)
link[-1] = str(dst / Path(link[-1]).name)
subprocess.run(link, check=True)
flags = [
    v
    for line in (cfg / "flags.make").read_text().splitlines()
    if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS ="))
    for v in shlex.split(line.split(" = ", 1)[1])
]
subprocess.run(
    ["c++", *flags, "-c", str(dst / cpp.name), "-o", str(dst / "moe.o")], check=True
)
args = shlex.split((cfg / "link.txt").read_text())
args[args.index("-o") + 1] = str(dst / Path(args[args.index("-o") + 1]).name)
args[next(i for i, v in enumerate(args) if v.endswith("/gather_qmm.cpp.o"))] = str(
    dst / "moe.o"
)
subprocess.run(args, cwd=b, check=True)
