import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Interleave router modes and draft depths on the local Qwen4 checkpoint."""

import argparse
import asyncio
import hashlib
import json

from prefill import (
    UUID,
    VIEW,
    D,
    ModelSettings,
    SchedulerConfig,
    Trace,
    VLMBatchedEngine,
    _generate_prompt,
    _run_single_test,
    checkpoint,
    mx,
    patch,
)
from quality import check

from omlx.patches import qwen35_moe_routed_decode as rd
from omlx.patches.mlx_lm_mtp import batch_generator as bg


from collections import Counter
from omlx.patches import row_exact_qmv as qmv

sys.path.insert(0, str(D / "d5"))
import production
from production import prepare, switch, audit
import time

production.validate = lambda: None
import ctypes, gc, resource, subprocess

lib = ctypes.PyDLL(str(D / "d6/probe.dylib"))
clock = lib.gpu_now
clock.restype = ctypes.c_double
cycles = []
events = []
call = bg._run_verify_cycle_chain


def gc_event(phase, info):
    events.append([clock(), phase, info["generation"]])


meter = ctypes.PyDLL(str(D / "d6/metrics.dylib"))
buf = (ctypes.c_double * 11)()


def counters():
    assert meter.metrics(buf) == len(buf)
    return list(buf)


def snap(state):
    u = resource.getrusage(resource.RUSAGE_SELF)
    s = state.stats
    return (
        time.thread_time() * 1000,
        time.process_time() * 1000,
        u.ru_majflt,
        u.ru_minflt,
        u.ru_inblock,
        u.ru_nvcsw,
        u.ru_nivcsw,
        s.backbone_ms,
        s.sample_ms,
        s.mtp_head_ms,
        s.cache_ops_ms,
        *counters(),
    )


import cProfile
import native

probe = ctypes.PyDLL(str(D / "d7/pc.dylib"))
mode = "plain"
profile = cProfile.Profile()


def timed(batch, state, **kw):
    before = state.stats.accepts
    depth = int(state.drafts.size) if state.drafts is not None else -1
    old = snap(state)
    if mode == "sample":
        probe.watch_mark(1)
    if mode == "count" and 16 <= len(cycles) < 36:
        profile.enable()
    t = clock()
    v = call(batch, state, **kw)
    end = clock()
    if mode == "count" and 16 <= len(cycles) < 36:
        profile.disable()
    if mode == "sample":
        probe.watch_mark(0)
    vals = [round(y - x, 5) for x, y in zip(old, snap(state))]
    cycles.append([t, end, depth, state.stats.accepts - before, *vals, meter.get_qos()])
    return v


def configure(e, variant):
    routing, policy = variant.split("-")
    switch(e, routing)

    fixed = int(policy) if policy.isdigit() else 0
    lm = e._adapter._language_model
    if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
        del e._adapter._omlx_mtp_depth_seed
    lm._omlx_mtp_depth = fixed or (2 if policy == "auto2" else 3)
    lm._omlx_mtp_depth_fixed = bool(fixed)
    assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (
        True,
        fixed or (2 if policy == "auto2" else 3),
    )
    assert bg._mtp_depth_fixed(e._adapter) == bool(fixed)


async def run(a):
    global mode
    checkpoint(VIEW)
    prepare()
    config = SchedulerConfig(
        prefill_step_size=2048,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    settings = ModelSettings(
        mtp_enabled=True,
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
    )
    e = VLMBatchedEngine(
        str(VIEW),
        trust_remote_code=True,
        model_settings=settings,
        scheduler_config=config,
    )
    out = D / "results" / "d7"
    out.mkdir(exist_ok=True)
    path = out / (a.tag + ".jsonl")
    qa = out / (a.tag + "-quality.jsonl")
    if path.exists() or qa.exists():
        raise ValueError(path)
    trace = path.with_suffix(".tsv")
    assert not trace.exists()
    lib.gpu_install()
    gc.callbacks.append(gc_event)
    serial = 0
    await e.start()
    bg._run_verify_cycle_chain = timed
    try:
        assert mx.device_info()["device_name"] == "Apple M1 Max"
        for profile in a.profiles:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, a.length, profile)
            for j in range(1 + a.reps):
                order = a.variants[:: 1 if j % 2 == 0 else -1]
                for v in order:
                    route, _, mode = v.partition("@")
                    if mode == "count" and j:
                        continue
                    configure(e, route)
                    native.change("rust" if mode == "rust" else "plain")
                    start_hits = native.counts()
                    if mode == "sample":
                        probe.watch_start()
                    if mode == "count":
                        globals()["profile"].clear()
                    t = Trace(e)
                    cycles.clear()
                    events.clear()
                    serial += 1
                    lib.gpu_mark(serial)
                    r = await _run_single_test(t, ids, a.tokens, len(ids))
                    lib.gpu_mark(0)
                    if mode == "sample":
                        n = probe.watch_stop(serial, bytes(path.with_suffix(".pc")))
                        assert n > 100
                    if mode == "count":
                        globals()["profile"].dump_stats(
                            str(out / f"{a.tag}-{profile}.prof")
                        )
                    for _ in range(500):
                        pending = lib.gpu_flush(bytes(trace))
                        if not pending:
                            break
                        await asyncio.sleep(0.002)
                    assert pending == 0
                    assert not r["cached_tokens"] and r["completion_tokens"] == a.tokens
                    if not j:
                        audit(e, route)
                    text = t.last.text
                    sha = hashlib.sha256(text.encode()).hexdigest()
                    hits = [b - a for a, b in zip(start_hits, native.counts())]
                    print("launch,live,cache,miss", hits, flush=True)
                    assert (
                        (hits[0] > 0 and hits[2] > 0)
                        if mode == "rust"
                        else not any(hits)
                    )
                    row = dict(
                        hits=hits,
                        variant=v,
                        profile=profile,
                        trial=j,
                        sha=sha,
                        events=list(events),
                        serial=serial,
                        cycles=cycles,
                        prompt_hash=hashlib.sha256(
                            json.dumps(ids).encode()
                        ).hexdigest(),
                        **r,
                    )
                    with path.open("a") as f:
                        print(json.dumps(row, ensure_ascii=False), file=f)
                    print(
                        profile,
                        v,
                        j,
                        sha[:8],
                        r["gen_tps"],
                        r["ttft_ms"],
                        len(cycles),
                        sum((z[1] - z[0]) > 0.040 for z in cycles),
                        round(max(z[1] - z[0] for z in cycles) * 1000, 1),
                        flush=True,
                    )
        for j in range(a.checks):
            for v in a.quality[j % len(a.quality) :] + a.quality[: j % len(a.quality)]:
                configure(e, v)
                await check(e, v, j, qa)
    finally:
        native.change("plain")
        await e.stop()


p = argparse.ArgumentParser()
p.add_argument("tag")
p.add_argument("--profiles", nargs="*", default=["novel_en"])
p.add_argument("--length", type=int, default=1025)
p.add_argument("--tokens", type=int, default=128)
p.add_argument("--reps", type=int, default=4)
p.add_argument(
    "--variants",
    nargs="+",
    default=["stock-auto", "new-auto", "stock-1", "new-1"],
)
p.add_argument(
    "--quality",
    nargs="+",
    default=["stock-auto", "new-auto"],
)
p.add_argument("--checks", type=int, default=2)
args = p.parse_args()
if not args.tag.replace("-", "").replace("_", "").isalnum():
    p.error("Use a short name without paths")
asyncio.run(run(args))
