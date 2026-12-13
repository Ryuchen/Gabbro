"""Build the 3-bit MoE tile variants beside the existing extension."""

import shlex
import subprocess
from pathlib import Path

d = Path(__file__).resolve().parents[1]
assert Path.home() == d / "home"
src = d.parent / "omlx/custom_kernels/quant_matmul/csrc"
dst = d / "lib/d23moe"
dst.mkdir(exist_ok=True)
b = next(
    Path("build").glob("temp*/omlx.custom_kernels.quant_matmul.*/build-default")
).resolve()
cfg = b / "CMakeFiles/mlx_extension.dir"
cpp = src / "gather_qmm.cpp"

code = cpp.read_text()
assert code.count("Unsupported DeepSeek MXFP4 block-list variant") == 1
marker = code.index("    default: {", code.index("switch (variant)"))
extra = "    case 5: return {64,64,32,2,2};\n    case 6: return {64,32,32,2,1};\n"
(dst / cpp.name).write_text(code[:marker] + extra + code[marker:])
metal = src / "gather_qmm.metal"
(dst / metal.name).write_text(
    metal.read_text()
    + "".join(
        f"\ninstantiate_deepseek_affine_blocks(float16_t, {bm}, {bn}, 32, {wm}, {wn}, 64, 3);"
        for bm, bn, wm, wn in [
            (16, 64, 1, 2),
            (32, 64, 1, 2),
            (64, 64, 2, 2),
            (64, 32, 2, 1),
        ]
    )
)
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
