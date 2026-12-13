import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from results31 import d, name, out, report

report()
dest = Path(sys.argv[1])
src = d / "d31"
docs = [out / (name + s) for s in (".md", ".csv")]
archive = out / (name + ".zip")
paths = [
    *docs,
    d / "results/d30/repeat.jsonl",
    *(p for p in (d / "lib/d31").iterdir() if p.suffix in (".cpp", ".metal")),
    *src.glob("*.py"),
    src / "run",
    out / "kernel.csv",
    d / "results/d19/serial.jsonl",
    src / "README.md",
    src / "summary.md",
    d / "results/d25/verify.jsonl",
    d / "results/d25/holdout.jsonl",
    d / "bench_resources.py",
    d / "prefill.py",
    *out.glob("*.json"),
    *out.glob("*.jsonl"),
    *(p for p in out.glob("*.log") if not p.name.startswith("build")),
    *(p for p in (d / "lib/d28").iterdir() if p.suffix in (".h", ".cpp", ".metal")),
    d / "gpu/times.mm",
    d / "gpu/build.sh",
]
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p, p.relative_to(d.parent))
    with zipfile.ZipFile(d / "results/d30/M1-Max-oMLX-D30.zip") as prev:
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
    with tempfile.TemporaryDirectory(dir=d / "tmp") as tmp:
        z.extractall(tmp)
        root = Path(tmp).resolve() / ".dev"
        outputs = [
            root / "results/d31" / f
            for f in (name + ".md", name + ".csv", "kernel.csv")
        ]
        expected = [p.read_bytes() for p in outputs]
        for doc in outputs:
            doc.unlink()
        subprocess.run(
            [sys.executable, str(root / "d31/results31.py")],
            env=dict(os.environ, PYTHONPATH=str(root)),
            check=True,
            capture_output=True,
            text=True,
            cwd=root,
        )
        assert [p.read_bytes() for p in outputs] == expected
        assert len(z.namelist()) == len(set(z.namelist()))
        print("Verified report and CSV regeneration from archive")
for p in [*docs, archive]:
    q = dest / p.name
    shutil.copyfile(p, q)
    assert p.read_bytes() == q.read_bytes()
    print(q, q.stat().st_size)
