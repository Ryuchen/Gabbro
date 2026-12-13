import shutil
import sys
import zipfile
from pathlib import Path

from score import d, name, out, score

score()
dest = Path(sys.argv[1])
src = d / "d21"
docs = [out / (name + s) for s in (".md", ".csv")]
archive = out / (name + ".zip")
paths = [
    *docs,
    *src.glob("*.py"),
    src / "run",
    src / "README.md",
    *out.glob("*.jsonl"),
    *out.glob("*.json"),
    out / "prefill.csv",
    out / "unit.log",
]
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p, p.relative_to(d.parent))
    with zipfile.ZipFile(d / "results/d20/M1-Max-oMLX-D20.zip") as prev:
        for i in prev.infolist():
            k = i.filename
            if k.startswith(".dev/") and (
                k.endswith(
                    (
                        ".py",
                        ".sh",
                        ".cpp",
                        ".h",
                        ".c",
                        "/run",
                        "/README.md",
                        "/workspace-D20.patch",
                    )
                )
                or k
                in (
                    ".dev/results/d20/split.jsonl",
                    ".dev/results/d20/long.jsonl",
                    ".dev/results/d20/long-repeat.jsonl",
                )
            ):
                z.writestr(i, prev.read(k))
    z.write(src / "README.md", "README.md")
    z.write(docs[0], "REPORT.md")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
for p in [*docs, archive]:
    q = dest / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q, q.stat().st_size)
