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

cache = {}
actual = rd.get_mlx_device_name
mode = None


def switch(e, routing):
    global mode
    if mode == routing:
        return
    modules = e._adapter._language_model.named_modules()
    for name, l in modules:
        for slot in ("_omlx_routed_decode_plan", "_omlx_row_exact_plans"):
            old = l.__dict__.pop(slot, None)
            if old is not None and mode is not None:
                cache[id(l), slot, mode] = old
            other = cache.get((id(l), slot, routing))
            if other is not None:
                l.__dict__[slot] = other
    rd.get_mlx_device_name = actual if routing == "new" else lambda: None
    qmv.get_mlx_device_name = rd.get_mlx_device_name
    mode = routing


def audit(e, v):
    counts = Counter()
    for name, l in e._adapter._language_model.named_modules():
        plan = l.__dict__.get("_omlx_routed_decode_plan")
        if plan and plan[-1] is not None:
            counts["separate" if plan[-1].topk_kernel is None else "fold"] += 1
        for key, p in l.__dict__.get("_omlx_row_exact_plans", {}).items():
            if p is None or len(key) != 3:
                continue
            t = dict(p.template)
            if t["N_SIZE"] in [8192, 4096, 2048] and t["K_SIZE"] in [2048, 4096]:
                counts["tiled" if t["ROWS"] > 1 else "single"] += 1
    print("audit", v, counts)
    if v.startswith("new"):
        assert counts["tiled"] and counts["separate"]
    else:
        assert counts["single"] and counts["fold"]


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
    out = D / "results" / "d2"
    out.mkdir(exist_ok=True)
    path = out / (a.tag + ".jsonl")
    qa = out / (a.tag + "-quality.jsonl")
    if path.exists() or qa.exists():
        raise ValueError(path)
    await e.start()
    try:
        assert mx.device_info()["device_name"] == "Apple M1 Max"
        for profile in a.profiles:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, a.length, profile)
            for j in range(1 + a.reps):
                for v in (
                    a.variants[j % len(a.variants) :]
                    + a.variants[: j % len(a.variants)]
                ):
                    configure(e, v)
                    t = Trace(e)
                    r = await _run_single_test(t, ids, a.tokens, len(ids))
                    assert not r["cached_tokens"] and r["completion_tokens"] == a.tokens
                    if not j:
                        audit(e, v)
                    text = t.last.text
                    sha = hashlib.sha256(text.encode()).hexdigest()
                    row = dict(
                        variant=v,
                        profile=profile,
                        trial=j,
                        sha=sha,
                        text=text,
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
                        len(text),
                        flush=True,
                    )
        for j in range(a.checks):
            for v in a.quality[j % len(a.quality) :] + a.quality[: j % len(a.quality)]:
                configure(e, v)
                await check(e, v, j, qa)
    finally:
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
