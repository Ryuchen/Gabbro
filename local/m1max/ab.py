"""Run one arm from a clean interpreter, with identical local model and probes."""

import asyncio
import ctypes as c
import hashlib
import json
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import mlx.core as mx
from cycles import cycles
from energy import Meter
from profile32 import cumulative, load_native

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / ".dev"
assert Path.home() == D / "home" and not sys.flags.optimize
arm = sys.argv[1]
assert arm in ("A1", "B1", "B2", "A2", "A0")
compare_loop = sys.argv[2:] == ["loop"]
if sys.argv[2:] and (not compare_loop or arm == "A0"):
    raise ValueError(sys.argv)
official = arm.startswith("A") and not compare_loop
src = D / "ab32/official" if official else ROOT
sys.path.insert(0, str(src))
fast = None if official else load_native()
lib = c.CDLL(str(D / "gpu/times.dylib"))
lib.gpu_now.restype = c.c_double
power = c.CDLL(str(D / "ab32/power.dylib"))
power.watts.restype = c.c_float
power.process_nj.restype = c.c_uint64
out = D / ("results/ab33" if compare_loop else "results/ab32")
out.mkdir(parents=True, exist_ok=True)
model = D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"
cases = [
    ("code_python", 299000, 512),
    ("novel_en", 105000, 512),
    ("code_mixed", 414000, 512),
    ("novel_ja", 20000, 512),
    ("code_python", 712000, 512),
    ("novel_en", 370000, 512),
    ("code_python", 1, 8192),
    ("novel_en", 2, 8192),
]


class Trace:
    def __init__(self, e):
        self.e = e
        self.ids = []

    async def stream_generate(self, **kwargs):
        original = self.e._engine.stream_outputs

        async def collect(*a, **kw):
            async for r in original(*a, **kw):
                self.ids.extend(r.new_token_ids)
                yield r

        self.start = lib.gpu_now()
        self.first = None
        with patch.object(self.e._engine, "stream_outputs", collect):
            async for part in self.e.stream_generate(**kwargs):
                if self.first is None and part.completion_tokens:
                    self.first = lib.gpu_now()
                self.last = part
                yield part


def watch(stop, points):
    while not stop.is_set():
        points.append((time.monotonic(), power.watts()))
        stop.wait(0.1)


def gpu(meter):
    elapsed, channels = meter.interval()
    amps = [v / 1e9 for _, name, u, v in channels if name == "GPU Energy" and u == "nJ"]
    assert len(amps) == 1
    return elapsed, amps[0]


async def main():
    import omlx

    assert Path(omlx.__file__).resolve().parent == src / "omlx"
    from omlx._torch_stub import install

    install()
    from bench_resources import request_stats

    from omlx.admin.benchmark import _generate_prompt, _run_single_test
    from omlx.custom_kernels.attention import fast as att
    from omlx.custom_kernels.quant_matmul import fast as quant
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.model_settings import ModelSettings
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.scheduler import SchedulerConfig

    lib.gpu_install()
    assert power.open_sensor() == 0 and power.watts() > 0
    assert power.process_nj() > 0
    meter = Meter()
    for module in (att, quant):
        path = Path(module._ext.__file__).resolve()
        print("kernel", path)
        assert path.is_relative_to(src / "omlx" if official else D / "lib")
    print("tree", omlx.__file__)
    cfg = SchedulerConfig(
        prefill_step_size=8192,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    settings = ModelSettings(
        mtp_enabled=arm != "A0",
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
        mtp_adaptive_max_depth=3,
    )
    e = VLMBatchedEngine(
        str(model),
        trust_remote_code=True,
        model_settings=settings,
        scheduler_config=cfg,
    )
    await e.start()
    try:
        prompts = {}
        for p, j, n in cases:
            if j > 1000:
                body = (src / "omlx/admin/bench_corpora" / (p + ".txt")).read_text()
                prompt = [int(z) for z in e.tokenizer.encode(body[j : j + 10000])[:n]]
            else:
                with patch(
                    "omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42 + j)
                ):
                    prompt = _generate_prompt(e.tokenizer, n, p)
            assert len(prompt) == n
            prompts[p, j, n] = prompt
        a = e._adapter
        if arm != "A0":
            lm = a._language_model
            lm._omlx_mtp_depth = 3
            lm._omlx_mtp_depth_fixed = False
            assert not bg._mtp_depth_fixed(a) and bg._resolve_mtp_chain_depth(a)[1] == 3
        stop = threading.Event()
        points = []
        th = threading.Thread(target=watch, args=(stop, points), daemon=True)
        th.start()
        serial = 0
        with (out / (arm + ".jsonl")).open("x") as f:

            async def one(case, warm):
                nonlocal serial
                serial += 1
                for attr in (
                    "_omlx_mtp_depth_seed",
                    "_omlx_mtp_loop_tax",
                    "_omlx_mtp_loop_tax_ts",
                ):
                    if hasattr(a, attr):
                        delattr(a, attr)
                p, j, n = case
                prompt = list(prompts[case])
                sha = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                trace = Trace(e)
                with (
                    nullcontext({}) if official else cumulative(fast) as hits,
                    cycles(arm.startswith("B"))
                    if compare_loop
                    else nullcontext() as timing,
                ):
                    if compare_loop:
                        hits["cycles"] = timing
                    async with request_stats(lib, mx, trace, serial) as resource:
                        meter.interval()
                        cpu0 = power.process_nj()
                        t0 = time.monotonic()
                        row = await _run_single_test(
                            trace,
                            prompt,
                            32 if warm else (256 if compare_loop else 128),
                            n,
                        )
                        t1 = time.monotonic()
                        cpu1 = power.process_nj()
                        elapsed, gpu_j = gpu(meter)
                log = dict(
                    arm=arm,
                    serial=serial,
                    profile=p,
                    trial=j,
                    n=n,
                    warm=warm,
                    sha=sha,
                    ids=trace.ids,
                    **row,
                    metrics=resource["metrics"],
                    t0=t0,
                    t1=t1,
                    gpu_j=gpu_j,
                    gpu_interval=elapsed,
                    process_j=(cpu1 - cpu0) / 1e9,
                    chunks=trace.last.benchmark_prefill_chunks,
                    hits=hits,
                )
                print(json.dumps(log), file=f, flush=True)
                print(
                    arm,
                    serial,
                    p,
                    j,
                    n,
                    warm,
                    row["processing_tps"],
                    row["gen_tps"],
                    round(gpu_j, 2),
                    round(log["process_j"], 2),
                    row["cached_tokens"],
                )
                assert (
                    not row["cached_tokens"]
                    and len(trace.ids) == row["completion_tokens"]
                )
                if compare_loop:
                    assert timing["cycles"] > 0
                    if arm.startswith("B"):
                        assert timing["native"] > 0, timing
                if not official and n == 8192:
                    assert hits["gemm"]["31"] == 80
                    prefill = [hit for hit in hits["qsa"] if hit[1] < n]
                    assert prefill == [(4096, 2051), (2044, 6147)] * 10 + [
                        (4096, 2051),
                        (2043, 6147),
                    ]

            if arm != "A0":
                for case in cases:
                    await one(case, True)
            await asyncio.sleep(3)
            idle0 = time.monotonic()
            await asyncio.sleep(3)
            idle1 = time.monotonic()
            for case in cases if arm.endswith("1") else reversed(cases):
                await one(case, False)
            await asyncio.sleep(2)
            stop.set()
            th.join()
            (out / (arm + "-energy.json")).write_text(
                json.dumps(dict(idle=[idle0, idle1], samples=points))
            )
    finally:
        power.close_sensor()
        await e.stop()


asyncio.run(main())
