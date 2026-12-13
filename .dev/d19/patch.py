from difflib import unified_diff
from pathlib import Path
from subprocess import check_output, run

from results import d, name, out

paths = ("omlx/patches/qwen35_gdn_verify_fused.py", "tests/test_qwen35_gdn_prework.py")
patch = out / (name + ".patch")
with patch.open("w") as f:
    for path in paths:
        before = (d / "d19/before" / Path(path).name).read_text()

        def diff(context, path=path, before=before):
            return "".join(
                unified_diff(
                    before.splitlines(True),
                    Path(path).read_text().splitlines(True),
                    "a/" + path,
                    "b/" + path,
                    n=context,
                )
            )

        full = diff(3)
        if path.startswith("tests/"):
            full = (
                diff(1).split("\n@@ -", 2)[0]
                + "\n@@ -"
                + diff(1).split("\n@@ -", 2)[1]
                + "\n@@ -"
                + full.split("\n@@ -", 2)[2]
            )
        f.write(full)
run(["git", "apply", "--reverse", "--check", str(patch)], check=True)
base = d / "d19/patch-check"
for path in paths:
    p = base / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(check_output(["git", "show", f"5872dbca:{path}"]))
run(["git", "apply", "--check", str(patch)], cwd=base, check=True)
run(["git", "apply", str(patch)], cwd=base, check=True)
for path in paths:
    compile((base / path).read_text(), path, "exec")
