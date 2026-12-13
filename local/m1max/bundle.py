"""Create a local arm64 application bundle and a separate source patch."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

root = Path.cwd()
dest = root / ".dev/results/ab33"
upstream = "5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f"


def git(*args):
    return subprocess.check_output(["git", *args])


def create():
    ref = git("rev-parse", "HEAD").decode().strip()
    assert not git("status", "--porcelain", "--untracked-files=no")
    files = [Path(n) for n in git("ls-files", "-z").decode().split("\x00") if n]
    native = []
    for base in ["omlx/custom_kernels", ".dev/lib/d28", ".dev/lib/d31"]:
        for p in sorted(Path(base).rglob("*")):
            if p.suffix in (".so", ".metallib"):
                native.append(p)
    native.extend([Path(".dev/gpu/times.dylib"), Path(".dev/ab32/power.dylib")])
    native.append(Path(".dev/d8/_d8.so"))
    assert len(native) == 18
    dest.mkdir(parents=True, exist_ok=True)
    files.extend(native)
    assert len(files) == len(set(files))
    archive = dest / "M1-Max-Native-arm64.zip"
    meta = dict(
        commit=ref, upstream=upstream, python="cp311", apple="M1 Max", sha256={}
    )
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        for p in files:
            if p.suffix == ".safetensors":
                assert p.is_relative_to("tests/fixtures/prefill_contract")
                assert p.read_bytes() == git("show", f"{upstream}:{p}")
            assert p.suffix not in (".gguf", ".sqlite3", ".env")
            assert not p.is_symlink(), p
            z.write(p, p)
            meta["sha256"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        z.writestr("M1-MANIFEST.json", json.dumps(meta, indent=2))
    with zipfile.ZipFile(archive) as z:
        assert all(
            hashlib.sha256(z.read(p)).hexdigest() == v
            for p, v in meta["sha256"].items()
        )
        assert len(z.namelist()) == len(files) + 1
    (dest / "M1-Max-Native.patch").write_bytes(
        git("diff", "--binary", "f5c33e5327934a312559a81d060fdb412fe39e61", ref)
    )
    (dest / "commit.txt").write_text(ref + "\n")
    print(ref, len(files), len(native), archive.stat().st_size)


if __name__ == "__main__":
    create()
