import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
from omlx.patches import qwen35_q4_mlp as mlp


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
    with patch.object(mlp, "get_mlx_device_name", return_value=None):
        await e.start()
    cls = mlp._VLMQuantizedPrefillLinear
    orig = mlp._linear_qmm
    saved = cls._route_q8_min_tokens
    lm = e._adapter._language_model
    lm._omlx_mtp_depth = 1
    lm._omlx_mtp_depth_fixed = True
    count = 0
    diffs = []

    def shadow(linear, x, variant):
        nonlocal count
        y = orig(linear, x, variant)
        if linear.bits == 8:
            count += 1
            base = mlp.nn.QuantizedLinear.__call__(linear, x)
            neq = mx.sum(base.view(mx.uint16) != y.view(mx.uint16)).item()
            if neq:
                diffs.append(
                    [
                        count,
                        tuple(x.shape),
                        y.shape[-1],
                        neq,
                        mx.max(mx.abs(base - y)).item(),
                    ]
                )
        return y

    try:
        with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
            ids = _generate_prompt(e.tokenizer, 8192, "novel_en")
        for mode in ("shadow", "stock", "q8"):
            cls._route_q8_min_tokens = saved if mode == "stock" else 8191
            mlp._linear_qmm = shadow if mode == "shadow" else orig
            if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                del e._adapter._omlx_mtp_depth_seed
            t = Trace(e)
            r = await _run_single_test(t, ids, 32, len(ids))
            assert not r["cached_tokens"] and r["completion_tokens"] == 32
            print(
                mode,
                count,
                len(diffs),
                diffs[:3],
                hashlib.sha256(t.last.text.encode()).hexdigest(),
                r["ttft_ms"],
            )
    finally:
        mlp._linear_qmm = orig
        cls._route_q8_min_tokens = saved
        await e.stop()


asyncio.run(run(None))
