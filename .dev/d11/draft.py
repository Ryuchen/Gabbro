"""Measure offloading MTP hidden projection with one or two tokens and four streams."""

import json
import statistics
import sys
import time

from layer import D, mx


def main():
    from omlx._torch_stub import install

    install()
    from omlx.custom_kernels.quant_matmul import ane

    root = D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"
    keys = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    mx.random.seed(42)
    name = "mtp.fc_hidden"
    cfg = json.loads((root / "config.json").read_text())["quantization"][name]
    tensors = mx.load(str(root / keys[name + ".weight"]))
    w, s, b = [tensors[name + "." + k] for k in ("weight", "scales", "biases")]
    s, b = s.astype(mx.float16), b.astype(mx.float16)
    dense = mx.contiguous(mx.dequantize(w, s, b, **cfg).astype(mx.float32))
    mx.eval(dense, w, s, b)
    assert dense.shape == (2048, 2048)
    with (D / "results/d11" / f"{sys.argv[1]}.jsonl").open("x") as out:
        for kind, builder in [
            ("fp16", ane.ane_compile_fp16_linear),
            ("int8", ane.ane_compile_linear),
        ]:
            model = builder(dense, 32)
            for n in (4, 8):
                x = mx.random.normal((n, 2048), dtype=mx.float16)
                mx.eval(x)

                def gpu(x=x):
                    return mx.quantized_matmul(x, w, s, b, transpose=True, **cfg)

                def npu(x=x, n=n, model=model):
                    planar = mx.contiguous(mx.pad(x, [(0, 32 - n), (0, 0)]).T)
                    return mx.contiguous(ane._ext.ane_planar(planar, model).T[:n])

                ref = gpu().astype(mx.float32)
                mx.eval(ref)
                ane.ane_profile_reset()
                ane.ane_profile_set_enabled(True)
                y = npu().astype(mx.float32)
                mx.eval(y)
                profile = ane.ane_profile_snapshot()["mlp"]
                ane.ane_profile_set_enabled(False)
                assert profile["operations"] == 1 and profile["ane0_eval_ns"] > 0
                error = mx.sqrt(mx.mean((ref - y) ** 2) / mx.mean(ref**2)).item()
                times = {"gpu": [], "ane": []}
                for j in range(34):
                    for key, fn in [("gpu", gpu), ("ane", npu)][
                        :: 1 if j % 2 == 0 else -1
                    ]:
                        t = time.perf_counter()
                        mx.eval(fn())
                        if j >= 4:
                            times[key].append((time.perf_counter() - t) * 1e6)
                assert not model.has_error()
                print(kind, n, error, *(statistics.median(v) for v in times.values()))
                print(
                    json.dumps(
                        dict(
                            kind=kind,
                            rows=n,
                            profile=profile,
                            relative_l2=error,
                            times_us=times,
                        )
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    main()
