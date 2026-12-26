# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
ROOT = ENGINE.parent
CPP = ROOT / "src/gabbro/cpp"
PIN = ENGINE / "toolchain.sha256"
MANIFEST = ENGINE / "artifacts.json"
TOOLCHAIN = Path(os.environ.get("RATTLE_METAL", ROOT.parent / "Rattle-Metal")).resolve()
MIR = Path(os.environ.get("MIR_DIR", ROOT / ".dev/engine/mir")).resolve()


def digest(base, paths):
    sha = hashlib.sha256()
    for path in sorted(paths):
        sha.update(path.relative_to(base).as_posix().encode() + b"\0")
        sha.update(hashlib.sha256(path.read_bytes()).digest())
    return sha.hexdigest()


def toolchain_hash():
    modules = "layers programs arm64 group scalar fragments tiles packed specialize darwin"
    paths = [TOOLCHAIN / "compiler" / (name + ".py") for name in modules.split()]
    paths.append(TOOLCHAIN / "compiler/export-layers.sh")
    paths.extend((TOOLCHAIN / "state").glob("*.rt"))
    for name in ("accepted_history", "gate_heads", "gdn_activation"):
        paths.append(TOOLCHAIN / "kernels" / (name + ".rt"))
    return digest(TOOLCHAIN, paths)


def inputs():
    return digest(
        ROOT,
        [
            *ENGINE.rglob("*.rt"), *ENGINE.rglob("*.metal.in"), *ENGINE.rglob("bindings.json"),
            ENGINE / "metal/library.json", ENGINE / "handles.json", ENGINE / "dispatch.json",
            CPP / "rattle/host.h", PIN,
        ],
    )


def outputs(base):
    paths = list((base / "rattle").glob("*.inc"))
    paths += [base / "rattle" / name for name in ("plans.s", "entries.h", "constants.h", "decode.h", "programs.h", "ane_hybrid.metal")]
    paths += [base / (p.stem + ".h") for p in (ENGINE / "kernels").glob("*.rt")]
    paths += [base / (p.stem + ".h") for p in (ENGINE / "kernels/tiles").glob("*.rt")]
    paths += [
        base / (name + ".h")
        for name in ("accepted_history", "gate_heads", "gdn_activation")
    ]
    return paths


def generate(source_hash, verify):
    if toolchain_hash() != PIN.read_text().strip():
        raise SystemExit("Rattle-Metal does not match engine/toolchain.sha256")
    if os.environ.get("RATTLE_ROOT"):
        subprocess.run(
            [
                "sh",
                "compiler/export-layers.sh",
                Path(os.environ["RATTLE_ROOT"]).resolve(),
                MIR,
                ENGINE,
            ],
            cwd=TOOLCHAIN,
            check=True,
        )
    if not MIR.is_dir():
        raise SystemExit(
            "Set MIR_DIR to the exported Qwen4 MIR or RATTLE_ROOT to a Stage 5 checkout"
        )
    with tempfile.TemporaryDirectory(dir=CPP) as tmp:
        out = Path(tmp)
        subprocess.run(
            [sys.executable, "-B", TOOLCHAIN / "compiler/layers.py", ENGINE, MIR, out],
            check=True,
        )
        files = outputs(out)
        hashes = {"source": source_hash, "generated": digest(out, files)}
        if inputs() != source_hash or toolchain_hash() != PIN.read_text().strip():
            raise SystemExit("Rattle inputs changed during compilation")
        if verify:
            if (
                hashes != json.loads(MANIFEST.read_text())
                or digest(CPP, outputs(CPP)) != hashes["generated"]
            ):
                raise SystemExit("Generated artifacts differ from Gabbro")
            return
        for path in files:
            target = CPP / path.relative_to(out)
            if not target.exists() or target.read_bytes() != path.read_bytes():
                path.replace(target)
        manifest = out / "artifacts.json"
        manifest.write_text(json.dumps(hashes, indent=2) + "\n")
        manifest.replace(MANIFEST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "generate", "verify", "pin"))
    action = parser.parse_args().action
    if action == "pin":
        PIN.write_text(toolchain_hash() + "\n")
        return
    source = inputs()
    if action != "build":
        generate(source, action == "verify")
        return
    hashes = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    if source != hashes.get("source"):
        generate(source, False)
    elif digest(CPP, outputs(CPP)) != hashes["generated"]:
        raise SystemExit(
            "Modified Rattle artifacts. Regenerate from source with make engine"
        )
    directory = ROOT / ".dev/cpp"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        obj = Path(tmp) / "plans.o"
        subprocess.run(
            [
                "/usr/bin/clang",
                "-arch",
                "arm64",
                "-c",
                CPP / "rattle/plans.s",
                "-o",
                obj,
            ],
            check=True,
        )
        obj.replace(directory / "rattle-plans.o")


if __name__ == "__main__":
    main()
