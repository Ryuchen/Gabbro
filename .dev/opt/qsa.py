import sys, shutil, subprocess, shlex
from pathlib import Path

src = Path("omlx/custom_kernels/attention/csrc")
base = Path(".dev/opt/steel_sparse_gqa_attention.h")
if not base.exists():
    shutil.copy(src / base.name, base)
s = base.read_text()
tag = sys.argv[1]
folder = Path(".dev/lib") / ("opt-" + tag)
folder.mkdir(exist_ok=True)
if "row" in tag:
    s = (
        s.replace(
            "constexpr short LDK = BK + padK;", "constexpr short LDK = DC + padK;"
        )
        .replace("KVs[(BK * LDV > DC * LDK) ? BK * LDV : DC * LDK]", "KVs[BK * LDV]")
        .replace("Ks_offset = sm * LDK + sn", "Ks_offset = sn * LDK + sm")
    )
    a = s.index("        thread T *values")
    b = s.index("      }\n      threadgroup_barrier", a)
    s = (
        s[:a]
        + """        *((threadgroup uint4 *)(KVs + k * LDK) + d8) = word;
"""
        + s[b:]
    )
    s = s.replace(
        "Ktile.template load<T, 1, 1, LDK, 1>", "Ktile.template load<T, 1, 1, 1, LDK>"
    ).replace("Ks_offset + dd * kFragSize * LDK", "Ks_offset + dd * kFragSize")
if "once" in tag:
    a = s.index("      for (int elem = lane; elem < H_PAD")
    b = s.index("      for (int elem = lane; elem < BK", a)
    q = (
        s[a:b]
        .replace("DC / 8", "D / 8")
        .replace(" +\n                                          dbase", "")
    )
    s = s[:a] + s[b:]
    s = (
        s.replace(
            "  for (int ktile",
            "\n".join(x[4:] for x in q.splitlines()) + "\n  for (int ktile",
        )
        .replace("LDQ = DC +", "LDQ = D +")
        .replace("Qs_offset + dd", "Qs_offset + dbase + dd")
    )
if "fast" in tag:
    s = s.replace(
        "const ulong candidate = ulong(raw_block) * ulong(kCompressRatio) +\n                                  ulong(slot % kCompressRatio);",
        "const uint candidate = raw_block * kCompressRatio + uint(slot % kCompressRatio);",
    ).replace(
        "candidate < ulong(params->kL) && candidate <= ulong(q_abs)",
        "raw_block < uint(params->kL) && candidate < uint(params->kL) && candidate <= uint(q_abs)",
    )
(folder / base.name).write_text(s)
metal = src / "sparse_gqa_attention.metal"
shutil.copy(metal, folder / metal.name)
b = next(Path("build").glob("temp*/omlx.custom_kernels.attention.*/build-default"))
cmds = [
    shlex.split(line)
    for line in (b / "CMakeFiles/mlx_extension_metallib.dir/build.make")
    .read_text()
    .splitlines()
    if "xcrun" in line and "sparse_gqa_attention" in line
]
comp = next(c for c in cmds if "-c" in c)
link = next(c for c in cmds if "-c" not in c)
air = folder / "qsa.air"
subprocess.run(
    comp[: comp.index("-MMD")] + ["-c", str(folder / metal.name), "-o", str(air)],
    check=True,
)
link[link.index(comp[-1])] = str(air)
link[-1] = str(folder / Path(link[-1]).name)
subprocess.run(link, check=True)
shutil.copy(next(Path(".dev/lib/skip").rglob("_ext*.so")), folder)
