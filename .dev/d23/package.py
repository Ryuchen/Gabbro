import shutil
import sys
import zipfile
from pathlib import Path

from check23 import d, name, out, valid

valid()
dest = Path(sys.argv[1])
src = d / "d23"
docs = [out / (name + s) for s in (".md", ".csv")]
archive = out / (name + ".zip")
paths = [
    *docs,
    *src.glob("*.py"),
    src / "run",
    src / "README.md",
    src / "detail",
    d / "d22/sample.txt",
    d / "lib/d23/direct.h",
    *out.glob("*.jsonl"),
    *out.glob("*.json"),
    *out.glob("*.tsv"),
    *(
        out / (n + ".log")
        for n in (
            "native",
            "detail",
            "modules",
            "unit",
            "moe",
            "compare",
            "micro",
            "trial",
        )
    ),
    d / "gpu/times.mm",
    d / "gpu/build.sh",
]
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p, p.relative_to(d.parent))
    with zipfile.ZipFile(d / "results/d22/M1-Max-oMLX-D22.zip") as prev:
        for i in prev.infolist():
            k = i.filename
            if (
                k.startswith(".dev/")
                and (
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
                    or k == ".dev/results/d20/long.jsonl"
                )
                and k not in z.namelist()
            ):
                z.writestr(i, prev.read(k))
    z.write(src / "README.md", "README.md")
    z.write(docs[0], "REPORT.md")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert not any(n.endswith((".safetensors", ".dylib", ".so")) for n in z.namelist())
for p in [*docs, archive]:
    q = dest / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q, q.stat().st_size)
