import json
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from statistics import median

import numpy as np
from core import CLUSTERS, OUT, P, jobs, pack, plan, run
from d11.layer import mx, weights

from omlx.custom_kernels.quant_matmul import ane
from omlx.patches import qwen35_ane_prefill as ap


def quant(x):
    a = x.astype(mx.float32)
    scale = mx.maximum(mx.max(mx.abs(a), axis=1, keepdims=True) / 127, 1e-12)
    return mx.round(a / scale).astype(mx.int8), scale


class Pipeline:
    def __init__(self, g, pool):
        self.g, self.pool = g, pool
        self.states = {}
        self.scratch = [np.empty((2048, 1024), np.int32) for _ in range(2)]
        for slot in (0, 1):
            obj = copy(g)
            obj._omlx_ane_gdn_cache = {}
            for size in (2048, 1024, 512):
                s = ap._compile_gdn(
                    obj, ap._AneGDNConfig(size, 0.5, 8, cpu_fraction=1 / 12)
                )
                assert s.cpu_outputs == 1024 and s.z_outputs == 4096
                self.states[slot, size] = s
        w, scale = quant(s.cpu_weight)
        mx.eval(w, scale)
        self.w, self.scale = pack(np.asarray(w)), scale.T

    def submit(self, slot, x, mode):
        n = x.shape[0]
        s = self.states[slot, n]
        count = jobs(n) if mode in ("cluster", "double4", "dynamic", "neon") else P
        if mode in ("native", "cluster"):
            y = ane.ane_cpu_fp16_affine_qmm_t(
                x,
                s.cpu_weight,
                s.weight,
                s.scales,
                s.biases,
                s.model,
                s.bits,
                8,
                s.group_size,
                1,
                count,
                True,
            )
            mx.async_eval(y)
            return y[:, 4096:], y[:, :4096], None
        planar = mx.contiguous(x.T)
        task = None
        if mode == "neon":
            xi, scale = quant(x)
            mx.eval(xi, scale, planar)
            y = self.scratch[slot][:n]
            task = (self.pool.submit(run, np.asarray(xi), self.w, y, count), y, scale)
            q = mx.quantized_matmul(
                x, s.weight, s.scales, s.biases, bits=s.bits, group_size=s.group_size
            )
        else:
            mx.eval(planar)
            q = ane.cpu_fp16_affine_qmm_t(
                x,
                s.cpu_weight,
                s.weight,
                s.scales,
                s.biases,
                s.bits,
                8,
                s.group_size,
                count,
                True,
            )
        mx.async_eval(q)
        if mode == "serial":
            mx.eval(q)
        z = ane._ext.ane_planar(planar, s.model)
        mx.async_eval(z)
        return q, z.T, task

    def call(self, x, mode):
        limit = 2 if mode in ("double", "double4", "dynamic", "neon") else 1
        pending = deque()
        result = []
        offset = 0

        def finish():
            q, z, task = pending.popleft()
            if task:
                future, y, scale = task
                future.result()
                cpu = (mx.array(y) * scale * self.scale).astype(mx.float16)
                q = mx.concatenate([cpu, q], axis=1)
            mx.eval(q, z)
            result.append((q, z))

        for i, (n, hybrid) in enumerate(plan(x.shape[0], mode in ("dynamic", "neon"))):
            if len(pending) == limit:
                finish()
            a = x[offset : offset + n]
            if hybrid:
                pending.append(self.submit(i % limit, a, mode))
            else:
                pending.append((self.g.in_proj_qkv(a), self.g.in_proj_z(a), None))
            offset += n
        while pending:
            finish()
        out = [mx.concatenate(parts, axis=0) for parts in zip(*result, strict=True)]
        mx.eval(out)
        return out


def errors(a, b):
    v = a.astype(mx.float32) - b.astype(mx.float32)
    return dict(max=mx.max(mx.abs(v)).item(), rms=mx.sqrt(mx.mean(v * v)).item())


def main():
    g, _ = weights()
    mx.random.seed(18)
    extended = sys.argv[1:] == ["extended"]
    rng = random.Random(19 if extended else 18)
    assert ane.cpu_shared_resource_available()
    print("topology", P, CLUSTERS, [jobs(n) for n in (512, 1024, 2048)])
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        (OUT / ("extended.jsonl" if extended else "pipeline.jsonl")).open("x") as f,
    ):
        p = Pipeline(g, pool)
        for length in (4608, 3583):
            x = mx.random.normal((length, 2048), dtype=mx.float16)
            ref = g.in_proj_qkv(x), g.in_proj_z(x)
            mx.eval(x, *ref)
            modes = [
                "native",
                "cluster",
                "serial",
                "async",
                "double",
                "dynamic",
                "neon",
            ]
            if extended:
                modes.append("double4")
            data = {k: [] for k in modes}
            for trial in range(11 if extended else 6):
                rng.shuffle(modes)
                for k in modes:
                    t = time.perf_counter()
                    q, z = p.call(x, k)
                    ms = (time.perf_counter() - t) * 1e3
                    if trial:
                        data[k].append(ms)
                    record = dict(length=length, trial=trial, mode=k, ms=ms)
                    if trial == 0:
                        record.update(
                            cpu=errors(q[:, :1024], ref[0][:, :1024]),
                            gpu=errors(q[:, 1024:], ref[0][:, 1024:]),
                            ane=errors(z, ref[1]),
                        )
                        print(k, length, round(ms, 2), record["cpu"], record["ane"])
                    print(json.dumps(record, allow_nan=False), file=f, flush=True)
            print(length, {k: round(median(v), 3) for k, v in data.items()})
        for s in p.states.values():
            ap._raise_if_latched(s.model)


if __name__ == "__main__":
    main()
