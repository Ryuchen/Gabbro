import json
import shutil
import sys
import zipfile
from pathlib import Path

from results import analyze, d, name, out, records

src = d / "d19"
analyze()
for file, n in (("native", 18), ("proposal16384", 12), ("final", 8), ("tiled", 8)):
    long = file in ("final", "tiled")

    def key(r, long=long):
        return r["case"] if long else (r["profile"], r["trial"])

    refs = {key(r): r["ids"] for r in records("serial-long" if long else "serial")}
    measured = [r for r in records(file) if r.get("trial", 1)]
    assert len(measured) == n
    assert all(r["ids"] == refs[key(r)] for r in measured)
    if long:
        assert all(r["aligned"] == [30, 30] for r in measured[:2])
trace = json.loads((out / "isolate-fixed.json").read_text())
assert len(trace["errors"]) == 110 and all(
    len(row) == 40 and max(row) == 0 for row in trace["errors"]
)
tests = {}
for label in ("target", "before", "full"):
    log = (out / (label + ".log")).read_text().splitlines()
    tests[label] = [s for s in log if s.startswith("FAILED ")] + [log[-1]]
assert set(tests["target"][:-1]) < set(tests["before"][:-1])
tests["sdpa"] = (out / "sdpa.log").read_text().splitlines()[-1]
(out / "tests.json").write_text(json.dumps(tests, indent=2))
docs = [out / (name + s) for s in (".md", ".patch", ".csv")]
paths = [
    *docs,
    *src.glob("*.py"),
    *src.glob("before/*.py"),
    src / "README.md",
    *out.glob("*.json"),
    *(p for p in out.glob("*.jsonl") if p.stat().st_size),
]
archive = out / (name + ".zip")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p, p.relative_to(d.parent))
    with zipfile.ZipFile(d / "results/d18/M1-Max-oMLX-D18.zip") as previous:
        for p in previous.namelist():
            if p.startswith(".dev/") and (
                p.endswith(
                    (".py", ".cpp", ".h", ".c", ".sh", "/run", ".patch", "/README.md")
                )
                or p
                in (
                    ".dev/results/d18/mtp.jsonl",
                    ".dev/results/d18/stock.jsonl",
                    ".dev/results/d18/verify.jsonl",
                )
            ):
                z.writestr(previous.getinfo(p), previous.read(p))
    z.write(src / "README.md", "README.md")
    z.write(docs[0], "REPORT.md")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
for p in [*docs, archive]:
    q = Path(sys.argv[1]) / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q.name, q.stat().st_size)
