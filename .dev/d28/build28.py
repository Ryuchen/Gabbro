"""Build the direct-load QSA variant beside the existing extension."""

import shlex
import subprocess
from pathlib import Path

from direct import generate
from shuffle28 import variants

d = Path(__file__).resolve().parents[1]
assert Path.home() == d / "home"
src = d.parent / "omlx/custom_kernels/attention/csrc"
dst = d / "lib/d28"
dst.mkdir(exist_ok=True)
b = next(
    Path("build").glob("temp*/omlx.custom_kernels.attention.*/build-default")
).resolve()
cfg = b / "CMakeFiles/mlx_extension.dir"
cpp = src / "sparse_gqa_attention.cpp"
s = cpp.read_text().replace(
    "key_tile == 64 || key_tile == 128",
    "key_tile == 64 || key_tile == 128 || (key_tile >= 65 && key_tile <= 73 && q.shape(1)==16 && q.dtype()==float16)",
)
s = s.replace(
    "constexpr int wm = 2;",
    "const int wm = (key_tile_ >= 65 && key_tile_ <= 73) ? 1 : 2;",
).replace("constexpr int hpad = 16;", "const int hpad = 8 * wm;")
assert s.count("65") >= 2
(dst / cpp.name).write_text(s)
generate(src, dst)

variants(dst)
metal = src / "sparse_gqa_attention.metal"
(dst / metal.name).write_text(
    metal.read_text()
    + """
#include "direct.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk65_dc64_gqa8_hp8_d256_wm1",
 direct_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle66.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk66_dc64_gqa8_hp8_d256_wm1",
 shuffle66_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle67.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk67_dc64_gqa8_hp8_d256_wm1",
 shuffle67_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle68.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk68_dc64_gqa8_hp8_d256_wm1",
 shuffle68_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle69.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk69_dc64_gqa8_hp8_d256_wm1",
 shuffle69_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle70.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk70_dc64_gqa8_hp8_d256_wm1",
 shuffle70_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle71.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk71_dc64_gqa8_hp8_d256_wm1",
 shuffle71_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle72.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk72_dc64_gqa8_hp8_d256_wm1",
 shuffle72_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
#include "shuffle73.h"
instantiate_kernel("qwen4_qsa_sparse_gqa_float16_bk73_dc64_gqa8_hp8_d256_wm1",
 shuffle73_qsa, half, 64, 64, 8, 8, 256, 1, uint, float)
"""
)
cmds = [
    shlex.split(line)
    for line in (b / "CMakeFiles/mlx_extension_metallib.dir/build.make")
    .read_text()
    .splitlines()
    if "xcrun" in line and "sparse_gqa_attention" in line
]
comp = next(c for c in cmds if "-c" in c)
link = next(c for c in cmds if "-c" not in c)
air = dst / "qsa.air"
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
    ["c++", *flags, "-c", str(dst / cpp.name), "-o", str(dst / "qsa.o")], check=True
)
args = shlex.split((cfg / "link.txt").read_text())
args[args.index("-o") + 1] = str(dst / Path(args[args.index("-o") + 1]).name)
args[
    next(i for i, v in enumerate(args) if v.endswith("/sparse_gqa_attention.cpp.o"))
] = str(dst / "qsa.o")
subprocess.run(args, cwd=b, check=True)
