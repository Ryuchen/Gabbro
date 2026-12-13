from kernels import bench, mx, Path
import json
from omlx.patches.deepseek_v4.switch_layers import _build_mxfp4_blocks
from omlx.custom_kernels.quant_matmul import fast

d = next(Path(".dev/checkpoints").iterdir())
idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
prefix = "language_model.model.layers.0.mlp.switch_mlp."
data = mx.load(str(d / idx[prefix + "gate_proj.weight"]))


def compare(parts, n):
    def get(key):
        a = [data[prefix + part + "_proj." + key] for part in parts]
        y = mx.concatenate(a, axis=1) if len(a) > 1 else a[0]
        return y if key == "weight" else y.astype(mx.float16)

    w, s, b = map(get, ["weight", "scales", "biases"])
    ids = mx.argsort(mx.random.uniform(shape=(n, 256)), axis=-1)[:, :8]
    inds = mx.sort(mx.flatten(ids))
    x = mx.random.normal((n * 8, 1, s.shape[-1] * 64)).astype(mx.float16)
    mx.eval(w, s, b, x, inds)

    def native(variant):
        meta, count = _build_mxfp4_blocks(inds, 256, 32)
        return fast.affine_gather_qmm_blocks(x, w, s, b, meta, count, 64, 3, variant)

    def stock():
        return mx.gather_qmm(
            x,
            w,
            s,
            b,
            rhs_indices=inds,
            transpose=True,
            group_size=64,
            bits=3,
            sorted_indices=True,
        )

    bench(f"{parts[0]}-{n}", {"stock": stock, "32x32": lambda: native(2)}, 5)


for n in (1024, 4096, 8191):
    for parts in (["gate", "up"], ["down"]):
        compare(parts, n)
