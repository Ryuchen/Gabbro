"""Measure single ANE and Metal on real layer-0 weights, random FP16 inputs."""

import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

D = Path(__file__).resolve().parents[1]
if Path.home() != D / "home" or Path(os.environ["TMPDIR"]) != D / "tmp":
    raise SystemExit("Use .dev/run")
sys.path.insert(0, str(D.parent))


def weights():
    root = D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    quant = json.loads((root / "config.json").read_text())["quantization"]
    shards = {}

    def read(key):
        file = index[key]
        if file not in shards:
            shards[file] = mx.load(str(root / file))
        return shards[file][key]

    def linear(path):
        prefix = "language_model.model.layers.0." + path
        w = read(prefix + ".weight")
        cfg = quant[prefix]
        proj = nn.QuantizedLinear(
            w.shape[-1] * 32 // cfg["bits"], w.shape[0], bias=False, **cfg
        )
        proj.weight = w
        for k in ("scales", "biases"):
            setattr(proj, k, read(prefix + "." + k).astype(mx.float16))
        mx.eval(proj.parameters())
        return proj

    return [
        SimpleNamespace(**{key: linear(prefix + key) for key in keys})
        for prefix, keys in [
            ("linear_attn.", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
            ("mlp.shared_expert.", ("gate_proj", "up_proj", "down_proj")),
        ]
    ]


def main():
    from omlx._torch_stub import install

    install()
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.patches import qwen35_ane_prefill as ap

    assert ane.ane_available()
    mx.random.seed(123)
    g, m = weights()
    print("loaded", ap._eligible_gdn(g), ap._eligible_pair(m))
    tag = sys.argv[1]
    fp16 = sys.argv[2:] == ["fp16"]
    if fp16:
        ane.ane_compile_linear = ane.ane_compile_fp16_linear
    with (D / "results/d11" / f"{tag}.jsonl").open("x") as out:
        for n in (1024, 2048, 4096):
            x = mx.random.normal((1, n, 2048), dtype=mx.float16)
            mx.eval(x)
            for kind, f in [
                ("gdn", 0.5),
                ("mlp", 0.125),
                ("mlp", 0.25),
                ("mlp", 0.5),
                ("mlp", 0.75),
            ]:
                if fp16 and kind != "gdn":
                    continue
                t = time.perf_counter()
                if kind == "gdn":
                    g._omlx_ane_gdn_config = ap._AneGDNConfig(n, f, 8)
                    state = g._omlx_ane_gdn_state = ap._compile_gdn(
                        g, g._omlx_ane_gdn_config
                    )

                    def gpu(x=x):
                        return tuple(linear(x) for linear in ap._gdn_linears(g))

                    def hybrid(x=x):
                        return ap._gdn_backend(g, x)
                else:
                    m._omlx_ane_prefill_config = ap._AnePrefillConfig(
                        n, f, 8, gpu_suffix_views=True
                    )
                    state = m._omlx_ane_prefill_state = ap._compile_pair(
                        m, m._omlx_ane_prefill_config
                    )

                    def gpu(x=x):
                        return (m.down_proj(nn.silu(m.gate_proj(x)) * m.up_proj(x)),)

                    def hybrid(x=x):
                        return (ap._backend(m, x),)

                assert state and state.model1 is None
                built = time.perf_counter() - t
                print("compiled", kind, n, f, round(built, 3))
                assert ane.ane_profile_set_enabled(True)
                ane.ane_profile_reset()
                a, b = gpu(), hybrid()
                assert a and b and b[0] is not None
                mx.eval(a, b)
                ap._raise_if_latched(state.model)
                profile = ane.ane_profile_snapshot()[kind]
                ane.ane_profile_set_enabled(False)
                diff = []
                for linear, r in zip(a, b, strict=True):
                    assert linear.shape == r.shape and mx.all(mx.isfinite(r)).item()
                    u, v = linear.astype(mx.float32), r.astype(mx.float32)
                    diff.append(mx.sqrt(mx.mean((u - v) ** 2) / mx.mean(u**2)).item())
                times = {"gpu": [], "hybrid": []}
                for j in range(10):
                    for key, fn in [("gpu", gpu), ("hybrid", hybrid)][
                        :: 1 if j % 2 == 0 else -1
                    ]:
                        t = time.perf_counter()
                        y = fn()
                        assert y and y[0] is not None
                        mx.eval(y)
                        if j >= 2:
                            times[key].append((time.perf_counter() - t) * 1000)
                ap._raise_if_latched(state.model)
                row = dict(
                    n=n,
                    kind=kind,
                    fraction=f,
                    compile_s=built,
                    profile=profile,
                    relative_l2=diff,
                    precision="fp16" if fp16 else "int8",
                    times=times,
                )
                print(json.dumps(row), file=out, flush=True)
                print(
                    kind,
                    n,
                    f,
                    *(round(statistics.median(v), 3) for v in times.values()),
                    diff,
                    profile,
                )


if __name__ == "__main__":
    main()
