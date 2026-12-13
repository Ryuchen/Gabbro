import json
import shutil
import sys
import zipfile
from pathlib import Path

from results import NAME, OUT

root = OUT.parents[2]
src = root / ".dev/d18"
chart = (src / "chart.html").read_text()
data = {
    str(i): json.loads((OUT / f"mmlu{i}-layers.json").read_text()) for i in [3317, 3377]
}
page = chart.replace("DATA_HERE", json.dumps(data, allow_nan=False))
assert "DATA_HERE" not in page
(OUT / f"{NAME}.html").write_text(page)
docs = [
    OUT / (NAME + s)
    for s in (".html", ".md", "-layers.csv", "-tokens.csv", "-mtp.csv", "-pipeline.csv")
]
archive = OUT / (NAME + ".zip")
paths = [
    *docs,
    *src.glob("*.py"),
    src / "README.md",
    src / "run",
    src / "build.sh",
    src / "chart.html",
    src / "neon.c",
    root / ".dev/run",
]
for k in (
    "pipeline",
    "extended",
    "mtp",
    "stock",
    "current",
    "ablate",
    "gate",
    "verify",
):
    paths.append(OUT / (k + ".jsonl"))
paths.extend(OUT.glob("*-layers.json"))
for group, files in {
    "d17": "prepare.sh accelerated.py",
    "d8": "controller.py graph.cpp layers.py loop.h build.sh",
    "d9": "mixed.py projection.py replay.py hyper.py router.py",
    "d11": "hybrid.py dual8.py layer.py",
    "results/d17": "workspace.patch stockextra-long.jsonl current-long.jsonl stock-speed.jsonl current-speed.jsonl",
}.items():
    paths.extend(root / ".dev" / group / name for name in files.split())
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        assert p.is_file() and not p.is_symlink()
        z.write(p, p.relative_to(root))
    z.write(src / "README.md", "README.md")
    z.write(OUT / (NAME + ".md"), "REPORT.md")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
for p in [*docs, archive]:
    q = Path(sys.argv[1]) / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q.name, q.stat().st_size)
