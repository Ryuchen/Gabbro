import hashlib, json, urllib.request, pathlib

D = pathlib.Path(__file__).resolve().parent
src = pathlib.Path("/Volumes/T1000/models/mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
dest = D / "checkpoints" / src.name
dest.mkdir(parents=True, exist_ok=True)
m = json.loads((D / "config/oq3e-manifest.json").read_text())
for name, info in m["files"].items():
    if name in {".gitattributes", "README.md", "oq_imatrix_report.json"}:
        continue
    f = dest / name
    if (src / name).is_file():
        if not f.exists():
            f.symlink_to(src / name)
        continue
    if name not in {
        "encoding_qwen4.py",
        "qwen4_detector.py",
        "model.safetensors.index.json",
        "generation_config.json",
    }:
        raise ValueError(name)
    if f.is_file():
        continue
    print(name, flush=True)
    for endpoint in ["raw", "resolve"]:
        try:
            url = f"https://huggingface.co/mlx-community/{src.name}/{endpoint}/{m['revision']}/{name}"
            with urllib.request.urlopen(url, timeout=12) as r:
                data = r.read(info["size"] + 1)
            assert (
                len(data) == info["size"]
                and hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                == info["git"]
            )
            with f.open("xb") as out:
                out.write(data)
            break
        except Exception as e:
            print(e)
    else:
        raise SystemExit("Unavailable: " + name)
