"""Connect a self-contained source/native bundle to the project's isolated dependencies."""

import shutil
from pathlib import Path

host = Path.cwd()
app = Path(__file__).resolve().parents[2]
assert app.is_relative_to(host / ".dev") and Path.home() == host / ".dev/home"
venv = app / ".venv"
if not venv.exists():
    venv.symlink_to(host / ".venv", target_is_directory=True)
assert venv.resolve() == (host / ".venv").resolve()
(app / ".dev/home").mkdir(exist_ok=True)
view = Path(".dev/checkpoints/Qwen4-35B-A3B-oQ3e-mtp")
target = app / view
target.mkdir(parents=True, exist_ok=True)
for f in (host / view).iterdir():
    if not f.is_file():
        continue
    dest = target / f.name
    if dest.exists():
        continue
    if f.is_symlink():
        dest.symlink_to(f.resolve())
    elif f.suffix in (".json", ".py") and f.stat().st_size < 5_000_000:
        shutil.copyfile(f, dest)
