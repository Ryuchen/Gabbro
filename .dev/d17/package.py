import csv
import hashlib
import shutil
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path

root = Path(__file__).resolve().parents[2]
assert Path.home() == root / ".dev/home"
out = Path(sys.argv[1])
r = root / ".dev/results/d17"
name = "M1-Max-oMLX-Official-AB"
docs = [r / (name + suffix) for suffix in (".html", "-qa.csv", "-speed.csv")]


class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.qa_count = 0
        self.tables = 0

    def handle_starttag(self, tag, attrs):
        assert tag not in (
            "iframe",
            "img",
            "link",
            "object",
            "embed",
        ) and "src" not in dict(attrs)
        if tag == "tr" and "data-group" in dict(attrs):
            self.qa_count += 1
        self.tables += int(tag == "table")


check = Check()
check.feed(docs[0].read_text())
check.close()
assert check.qa_count == 210 and check.tables == 5
for p, n in zip(docs[1:], (210, 9), strict=True):
    with p.open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == n
sources = {
    "d17": "prepare.sh compare.py accelerated.py report.py template.html README.md package.py",
    "d8": "graph.cpp loop.h controller.py layers.py build.sh",
    "d9": "hyper.py mixed.py projection.py replay.py router.py",
    "d11": "hybrid.py dual8.py",
}
paths = [root / ".dev/run", r / "workspace.patch", *docs]
for group, files in sources.items():
    paths.extend(root / ".dev" / group / f for f in files.split())
for tag, kinds in (
    ("current", ["qa", "speed", "long"]),
    ("stock", ["qa", "speed"]),
    ("stockextra", ["long", "repeat", "speed"]),
):
    paths.extend(r / f"{tag}-{kind}.jsonl" for kind in kinds)
archive = r / (name + ".zip")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    sums = []
    for p in paths:
        assert p.is_file() and not p.is_symlink()
        path = str(p.relative_to(root))
        z.write(p, path)
        sums.append(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + path)
    z.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    z.write(root / ".dev/d17/README.md", "README.md")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
out.mkdir(parents=True, exist_ok=True)
for p in [*docs, archive]:
    q = out / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q.name, q.stat().st_size)
