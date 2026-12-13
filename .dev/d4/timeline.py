"""Profile the local Qwen4 engine. Use .dev/run from this checkout."""

import argparse
import asyncio
import ctypes
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefill import (
    VIEW,
    D,
    ModelSettings,
    SchedulerConfig,
    VLMBatchedEngine,
    _generate_prompt,
    _run_single_test,
    checkpoint,
    mx,
)

from omlx.patches.mlx_lm_mtp import batch_generator as bg

G = D / "gpu"
out = D / "results/gpu"
lib = ctypes.CDLL(str(G / "times.dylib"))
lib.gpu_now.restype = ctypes.c_double
clock = lib.gpu_now
cycles = []
stats = []
chain = bg._run_verify_cycle_chain
log_stats = bg._log_mtp_stats


events = []


def observe(obj, method, label=None):
    original = getattr(obj, method)

    def measured(*a, **kw):
        start = clock()
        try:
            return original(*a, **kw)
        finally:
            events.append((label or method, start, clock()))

    setattr(obj, method, measured)


def enable():
    from mlx_vlm.models.qwen4_exp import language as lang

    for name in [
        "_chain_next_drafts",
        "_call_backbone_captured",
        "_chain_rollback",
        "_context_copy_drafts",
    ]:
        observe(bg, name)
    for name in ["_call_host", "_host_ngram_indices", "schedule_host_inputs"]:
        observe(lang.Qwen4ExpNGramEmbedding, name)
    observe(lang.DiskBackedShardedEmbedding, "gather_host")
    observe(bg._CoarseDraftHead, "hidden", "draft_hidden")
    observe(bg._CoarseDraftHead, "greedy_token", "draft_token")
    observe(mx, "async_eval")
    observe(lang.Qwen4ExpDecoderLayer, "__call__", "layer")


def cycle(batch, state, **kw):
    before = clock()
    depth = int(state.drafts.size) if state.drafts is not None else -1
    n = state.stats.accepts
    result = chain(batch, state, **kw)
    cycles.append([before, clock(), depth, state.stats.accepts - n])
    return result


def log(uid, stats_obj, finish_reason):
    stats.append(dataclasses.asdict(stats_obj))
    return log_stats(uid, stats_obj, finish_reason)


class Trace:
    def __init__(self, e):
        self.engine = e
        self.first = None

    async def stream_generate(self, **kwargs):
        self.start = clock()
        async for part in self.engine.stream_generate(**kwargs):
            if part.completion_tokens:
                now = clock()
                if self.first is None:
                    self.first = now
                self.last = now
            self.part = part
            yield part


async def main(a):
    assert a.tag.replace("-", "").isalnum()
    assert a.detail == (os.getenv("MLX_MAX_OPS_PER_BUFFER") == "0")
    prefix = out / a.tag
    table = prefix.with_suffix(".tsv")
    logs = prefix.with_suffix(".jsonl")
    assert not table.exists() and not logs.exists()
    checkpoint(VIEW)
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
    lib.gpu_install()
    await e.start()
    try:
        lm = e._adapter._language_model
        print(
            "device",
            mx.device_info(),
            "MLX",
            mx.__version__,
            bg._resolve_mtp_chain_depth(e._adapter),
            flush=True,
        )
        for key in ("gate_up_proj", "down_proj"):
            pr = getattr(lm.model.layers[0].mlp.switch_mlp, key)
            print(
                key,
                pr.bits,
                pr.group_size,
                [
                    (k, w.shape, str(w.dtype))
                    for k, w in pr.items()
                    if isinstance(w, mx.array)
                ],
            )
        bg._run_verify_cycle_chain = cycle
        bg._log_mtp_stats = log
        enable()
        serial = 0
        for profile in a.profiles:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, a.length, profile)
            for mode in a.modes:
                fixed = int(mode) if mode.isdigit() else 0
                lm._omlx_mtp_depth = fixed or 3
                lm._omlx_mtp_depth_fixed = bool(fixed)
                assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (True, fixed or 3)
                for j in range(a.reps + 1):
                    serial += 1
                    if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                        del e._adapter._omlx_mtp_depth_seed
                    cycles.clear()
                    events.clear()
                    stats.clear()
                    t = Trace(e)
                    lib.gpu_mark(serial if j else 0)
                    r = await _run_single_test(t, ids, a.tokens, len(ids))
                    lib.gpu_mark(0)
                    assert not r["cached_tokens"] and r["completion_tokens"] == a.tokens
                    mx.synchronize()
                    for _ in range(500):
                        pending = lib.gpu_flush(os.fsencode(table))
                        if not pending:
                            break
                        await asyncio.sleep(0.01)
                    assert pending == 0
                    row = dict(
                        serial=serial,
                        mode=mode,
                        trial=j,
                        profile=profile,
                        start=t.start,
                        first=t.first,
                        last=t.last,
                        cycles=cycles,
                        events=events,
                        stats=stats,
                        sha=hashlib.sha256(t.part.text.encode()).hexdigest(),
                        prompt_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        **r,
                    )
                    with logs.open("a") as f:
                        print(json.dumps(row), file=f)
                    print(
                        serial,
                        profile,
                        mode,
                        j,
                        r["gen_tps"],
                        r["ttft_ms"],
                        len(cycles),
                        len(stats),
                        row["sha"][:8],
                        flush=True,
                    )
    finally:
        bg._run_verify_cycle_chain = chain
        bg._log_mtp_stats = log_stats
        await e.stop()


p = argparse.ArgumentParser()
p.add_argument("tag")
p.add_argument("--detail", action="store_true")
p.add_argument("--length", type=int, default=1025)
p.add_argument("--tokens", type=int, default=128)
p.add_argument("--reps", type=int, default=3)
p.add_argument("--modes", nargs="+", default=["auto"])
p.add_argument("--profiles", nargs="+", default=["novel_en", "code_python"])
asyncio.run(main(p.parse_args()))
