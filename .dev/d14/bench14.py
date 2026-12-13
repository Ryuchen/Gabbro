import asyncio
import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch
from uuid import UUID

import mlx.core as mx
from d11 import hybrid
from prefill import (
    VIEW,
    D,
    ModelSettings,
    SchedulerConfig,
    Trace,
    VLMBatchedEngine,
    _generate_prompt,
    _run_single_test,
)

prepare, dispatch = hybrid.prepare, hybrid.dispatch
states = []


@contextmanager
def capture(*args):
    with prepare(*args) as plans:
        yield plans
    for module, _, s in plans.items:
        assert (
            s.bits == 8
            and s.qkv_outputs == 8192
            and s.z_outputs == 4096
            and not (s.b_outputs or s.a_outputs)
        )
        n = 1024
        w = mx.contiguous(
            mx.dequantize(
                s.weight[:n],
                s.scales[:n],
                s.biases[:n],
                bits=s.bits,
                group_size=s.group_size,
            )
        )
        assert w.dtype == mx.float16 and w.shape == (n, 2048)
        tri = replace(
            s,
            cpu_outputs=n,
            cpu_weight=w,
            weight=s.weight[n:],
            scales=s.scales[n:],
            biases=s.biases[n:],
        )
        mx.eval(w, tri.weight, tri.scales, tri.biases)
        states.append((module, s, tri))
    assert len(states) == 30


async def main():
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.patches import qwen35_ane_prefill as ap
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    path = D / "results/d14" / (sys.argv[1] + ".jsonl")
    if path.exists():
        raise FileExistsError(path)
    config = SchedulerConfig(
        prefill_step_size=4096,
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
        **hybrid.settings(2048, "int8"),
    )
    e = VLMBatchedEngine(
        str(VIEW),
        trust_remote_code=True,
        model_settings=settings,
        scheduler_config=config,
    )
    with capture("int8"):
        await e.start()
    try:
        lm = e._adapter._language_model
        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
            del e._adapter._omlx_mtp_depth_seed
        lm._omlx_mtp_depth_fixed = True
        sched = e._engine.engine.scheduler
        print(
            "floor",
            sched._qwen35_prefill_floor,
            "ple",
            lm.ple_gathers_ahead(),
            "cluster",
            ane.cpu_shared_resource_available(),
        )
        sched._qwen35_prefill_floor = 0
        sched._qwen4_coalesce_first = False
        for m, _, tri in states:
            m._omlx_ane_gdn_state = tri
        actual = ane.ane_cpu_fp16_affine_qmm_t
        project = ap._gdn_backend_exact
        ahead = lm.prefetch_ple
        for n, tokens, modes in [
            (4097, 16, ["serial", "lookahead", "batch", "submit"]),
            (2049, 128, ["mtp1", "mtp2"]),
        ]:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, n, "code_python")
            for j in range(4):
                order = (
                    modes[j % len(modes) :] + modes[: j % len(modes)]
                    if n == 4097
                    else modes[:: 1 if j % 2 == 0 else -1]
                )
                for mode in order:
                    step = 2048 if mode in ("serial", "lookahead") else 4096
                    sched.config.prefill_step_size = step
                    depth = 2 if mode == "mtp2" else 1
                    lm._omlx_mtp_depth = depth
                    assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (True, depth)
                    calls = []
                    aheads = []
                    submissions = []

                    def count(*args, calls=calls, **kwargs):
                        calls.append((args[6], args[10]))
                        return actual(*args, **kwargs)

                    def prefetch(ids, current, mode=mode, aheads=aheads):
                        if mode == "serial" and current.shape[1]:
                            return
                        aheads.append([ids.shape[1], current.shape[1]])
                        return ahead(ids, current)

                    def tile(*args, mode=mode, submissions=submissions, **kwargs):
                        y = project(*args, **kwargs)
                        if mode == "submit" and y is not None:
                            mx.async_eval(*y)
                            submissions.append(1)
                        return y

                    t = Trace(e)
                    with (
                        patch.object(ane, "ane_cpu_fp16_affine_qmm_t", count),
                        patch.object(lm, "prefetch_ple", prefetch),
                        patch.object(ap, "_gdn_backend_exact", tile),
                        dispatch("fused") as stats,
                    ):
                        r = await _run_single_test(t, ids, tokens, n)
                    counters = ane.ane_profile_snapshot()["gdn"]
                    chunks = t.last.benchmark_prefill_chunks
                    sha = hashlib.sha256(t.last.text.encode()).hexdigest()
                    print(
                        mode,
                        j,
                        chunks,
                        aheads,
                        len(calls),
                        len(submissions),
                        r["processing_tps"],
                        r["ttft_ms"],
                        r["gen_tps"],
                        sha[:9],
                        flush=True,
                    )
                    assert not r["cached_tokens"] and r["completion_tokens"] == tokens
                    assert chunks == (
                        [2048, 2048] if n == 4097 and step == 2048 else [n - 1]
                    )
                    assert (
                        calls == [(8, 8)] * (30 * ((n - 1) // 2048))
                        and counters["operations"] == len(calls)
                        and counters["cpu_matmul_ns"] > 0
                    )
                    assert len(submissions) == (60 if mode == "submit" else 0)
                    assert any(c > 0 for _, c in aheads) == (mode == "lookahead")
                    row = dict(
                        **r,
                        mode=mode,
                        trial=j,
                        step=step,
                        chunks=chunks,
                        ple=aheads,
                        calls=len(calls),
                        submissions=len(submissions),
                        mtp=depth,
                        sha=sha,
                        counts=counters,
                        **stats,
                    )
                    with path.open("a") as out:
                        print(json.dumps(row), file=out)
    finally:
        await e.stop()


if __name__ == "__main__":
    asyncio.run(main())
