import difflib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from verify import d, name, out, verify

verify()
src = d / "d20"


def delta(path):
    before = (src / "before" / Path(path).name).read_text().splitlines(True)
    return "".join(
        difflib.unified_diff(
            before, Path(path).read_text().splitlines(True), "a/" + path, "b/" + path
        )
    )


bf = out / (name + ".patch")
bf.write_text(
    "".join(
        delta(p)
        for p in [
            "omlx/patches/qwen35_gdn_prework.py",
            "omlx/patches/qwen35_gdn_verify_fused.py",
            "tests/test_qwen35_gdn_prework.py",
        ]
    )
)
nax = out / "NAX-test.patch"
nax.write_text(delta("tests/test_mlx_lm_mtp_patch.py"))
workspace = out / "workspace-D20.patch"
workspace.write_bytes(
    subprocess.check_output(["git", "diff", "HEAD", "--", "omlx", "tests"])
)
for p in (workspace, nax, bf):
    subprocess.run(["git", "apply", "--reverse", "--check", str(p)], check=True)
docs = [out / (name + ext) for ext in (".md", ".csv", ".patch")]
archive = out / (name + ".zip")
paths = [
    *docs,
    nax,
    workspace,
    src / "README.md",
    *out.glob("*.jsonl"),
    out / "decode.csv",
    out / "sweep.json",
    out / "replay.json",
    d / "gpu/build.sh",
    d / "gpu/times.mm",
    d / "results/d19/serial.jsonl",
    d / "d19/sdpa.py",
    d / "results/d19/sdpa.log",
    *(
        out / (file + ".log")
        for file in ("local", "final-tests", "red", "full", "chat")
    ),
]
paths.extend(
    p
    for p in src.glob("*.py")
    if p.name not in ("bf.py", "probe_test.py", "package.py")
)
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p, p.relative_to(d.parent))
    with zipfile.ZipFile(d / "results/d19/M1-Max-oMLX-D19.zip") as previous:
        for path in previous.namelist():
            if (
                path.startswith(".dev/")
                and "/d19/" not in path
                and path.endswith(
                    (".py", ".cpp", ".h", ".c", ".sh", "/run", "/README.md")
                )
                and path not in z.namelist()
            ):
                z.writestr(previous.getinfo(path), previous.read(path))
    z.write(src / "README.md", "README.md")
    z.write(docs[0], "REPORT.md")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)
for p in [*docs, archive]:
    q = dest / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q.name, q.stat().st_size)
