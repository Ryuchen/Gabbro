import json
import random
import sys
import time
from dataclasses import replace
from statistics import median

from d11.layer import D, mx, weights

from omlx._torch_stub import install


def main():
    install()
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.patches import qwen35_ane_prefill as ap

    g, _ = weights()
    mx.random.seed(123)
    rng = random.Random(123)
    n = 2048
    x = mx.random.normal((1, n, 2048), dtype=mx.float16)
    mx.eval(x)
    cfg = ap._AneGDNConfig(n, 0.5, 8, cpu_fraction=1024 / 12288)
    s = g._omlx_ane_gdn_state = ap._compile_gdn(g, cfg)
    assert s.cpu_outputs == 1024 and s.bits == 8
    variants = {
        f"{kind}{w}": replace(cfg, cpu_threads=w, cpu_shared_resource=kind == "split")
        for kind in ("split", "bnns")
        for w in (1, 2, 4, 6, 8, 10)
    }

    def call(k):
        g._omlx_ane_gdn_config = variants[k]
        ys = ap._gdn_backend(g, x)
        assert ys is not None
        mx.eval(ys)
        return ys

    ref = call("split8")
    keys = list(variants)
    data = {k: dict(wall=[], cpu=[], delta=0) for k in keys}
    assert ane.ane_profile_set_enabled(True)
    for i in range(18):
        rng.shuffle(keys)
        for k in keys:
            ane.ane_profile_reset()
            t = time.perf_counter_ns()
            ys = call(k)
            ms = (time.perf_counter_ns() - t) / 1e6
            p = ane.ane_profile_snapshot()["gdn"]
            assert p["operations"] == 1 and p["cpu_matmul_ns"] > 0
            if i == 1:
                data[k]["delta"] = max(
                    mx.max(mx.abs(y - a)).item() for a, y in zip(ref, ys, strict=True)
                )
            if i >= 3:
                data[k]["wall"].append(ms)
                data[k]["cpu"].append(p["cpu_matmul_ns"] / 1e6)
    ane.ane_profile_set_enabled(False)
    ap._raise_if_latched(s.model)
    for k, d in data.items():
        print(k, round(median(d["wall"]), 3), round(median(d["cpu"]), 3), d["delta"])
    (D / "results/d14" / f"{sys.argv[1]}.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
