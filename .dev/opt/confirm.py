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
    from mlx_vlm.models.qwen4_exp import hc_fused as hc

    down = hc._down_rps
    calls = Counter()

    def probe(n):
        calls[n] += 1
        return 4 if n <= 3 else down(n)

    def candidate(n):
        return 4 if n <= 3 else down(n)

    lm = e._adapter._language_model
    try:
        for name, length, nt, rounds in [("q8", 8192, 32, 3), ("hc", 1025, 128, 6)]:
            lm._omlx_mtp_depth = 1 if name == "hc" else 3
            lm._omlx_mtp_depth_fixed = name == "hc"
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, length, "novel_en")
            with (D / "results/opt" / (name + "-novel.jsonl")).open("x") as out:
                for j in range(rounds + 1):
                    for mode in [name, "stock"][:: 1 if j % 2 == 0 else -1]:
                        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                            del e._adapter._omlx_mtp_depth_seed
                        cls._route_q8_min_tokens = 8191 if mode == "q8" else saved
                        hc._down_rps = (
                            (probe if not j else candidate) if mode == "hc" else down
                        )
                        t = Trace(e)
                        r = await _run_single_test(t, ids, nt, len(ids))
                        assert not r["cached_tokens"] and r["completion_tokens"] == nt
                        sha = hashlib.sha256(t.last.text.encode()).hexdigest()
                        print(mode, j, sha[:12], r["ttft_ms"], r["gen_tps"], calls)
                        print(
                            json.dumps(dict(mode=mode, j=j, sha=sha, **r)),
                            file=out,
                            flush=True,
                        )
                        if mode == "hc":
                            assert calls
    finally:
        hc._down_rps = down
        cls._route_q8_min_tokens = saved
        await e.stop()


asyncio.run(run(None))
