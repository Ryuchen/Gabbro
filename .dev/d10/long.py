import asyncio
import hashlib
import json
import sys
from unittest.mock import patch
from uuid import UUID

from qsa import D, mx, use_extension


async def main():
    fast = use_extension()
    from prefill import (
        VIEW,
        ModelSettings,
        SchedulerConfig,
        Trace,
        VLMBatchedEngine,
        _generate_prompt,
        _run_single_test,
    )

    path = D / "results/d10" / (sys.argv[1] + ".jsonl")
    if path.exists():
        raise FileExistsError(path)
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
    await e.start()
    from mlx_vlm.models.qwen4_exp import qsa_fast as qsa

    scheduler = e._engine.engine.scheduler
    lm = e._adapter._language_model
    if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
        del e._adapter._omlx_mtp_depth_seed
    lm._omlx_mtp_depth = 1
    lm._omlx_mtp_depth_fixed = True
    old = fast.sparse_gqa_attention

    def measure(*args, **kw):
        assert kw == dict(key_tile=64, dimension_tile=64) and args[0].shape[1] == 16
        calls.append((args[0].shape[2], args[5]))
        y = old(*args, **dict(kw, key_tile=tile))
        if audit:
            z = old(*args, **dict(kw, key_tile=65))
            equal.append(mx.array_equal(z.view(mx.uint8), y.view(mx.uint8)).item())
        return y

    fast.sparse_gqa_attention = measure
    try:
        suite = [
            (4096, [(8192, 64)], 0),
            (8192, [(8192, 64), (8192, 65)], 2),
            (16384, [(8192, 64), (16384, 64)], 2),
        ]
        if sys.argv[2:] == ["warm"]:
            suite = [(8192, [(8192, 64), (8192, 65)], 4)]
        for length, cases, reps in suite:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, length, "code_python")
            for j in range(1 if reps == 0 else reps):
                for step, tile in cases[:: 1 if j % 2 == 0 else -1]:
                    calls = []
                    equal = []
                    audit = length == 4096
                    scheduler.config.prefill_step_size = step
                    t = Trace(e)
                    r = await _run_single_test(t, ids, 12, length)
                    chunks = t.last.benchmark_prefill_chunks
                    assert (
                        r["cached_tokens"] == 0
                        and r["completion_tokens"] == 12
                        and sum(chunks) == length - 1
                    )
                    assert not qsa._NATIVE_QSA_MAIN_DISABLED and calls, (
                        qsa._NATIVE_QSA_MAIN_DISABLED,
                        len(calls),
                    )
                    if audit:
                        assert all(equal)
                    row = dict(
                        length=length,
                        trial=j if sys.argv[2:] == ["warm"] else j + 1,
                        step=step,
                        tile=tile,
                        chunks=chunks,
                        calls=calls,
                        checked=len(equal),
                        sha=hashlib.sha256(t.last.text.encode()).hexdigest(),
                        **r,
                    )
                    with path.open("a") as f:
                        print(json.dumps(row), file=f)
                    print(
                        length,
                        step,
                        tile,
                        chunks,
                        len(calls),
                        row["sha"][:10],
                        r["processing_tps"],
                        r["ttft_ms"],
                        round(r["peak_memory_bytes"] / 2**30, 3),
                        flush=True,
                    )
    finally:
        fast.sparse_gqa_attention = old
        await e.stop()


if __name__ == "__main__":
    asyncio.run(main())
