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
    hits = Counter()

    def probe(layer, x, variant):
        hits[layer.bits, layer.group_size, tuple(x.shape), layer.weight.shape[0]] += 1
        return orig(layer, x, variant)

    try:
        layers = Counter(
            (l.bits, l.group_size, l.weight.shape[0])
            for n, l in e._adapter._language_model.named_modules()
            if type(l) is cls
        )
        print("layers", layers, "floor", saved)
        if not any(k[0] == 8 for k in layers):
            return
        with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
            ids = _generate_prompt(e.tokenizer, 8192, "code_python")
        with (D / "results/opt/q8.jsonl").open("x") as out:
            for j in range(4):
                for v in ["stock", "q8"][:: 1 if j % 2 == 0 else -1]:
                    cls._route_q8_min_tokens = 8191 if v == "q8" else saved
                    mlp._linear_qmm = probe if not j else orig
                    hits.clear()
                    t = Trace(e)
                    r = await _run_single_test(t, ids, 64, len(ids))
                    assert not r["cached_tokens"] and r["completion_tokens"] == 64
                    sha = hashlib.sha256(t.last.text.encode()).hexdigest()
                    print(v, j, sha[:12], r["ttft_ms"], r["gen_tps"], hits)
                    print(
                        json.dumps(dict(mode=v, j=j, sha=sha, **r)),
                        file=out,
                        flush=True,
                    )
                    if not j and v == "q8" and not any(k[0] == 8 for k in hits):
                        return
    finally:
        mlp._linear_qmm = orig
        cls._route_q8_min_tokens = saved
        await e.stop()


asyncio.run(run(None))
