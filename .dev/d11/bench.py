"""Model A/B with MLX native phase counters. One isolated engine per process."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

D = Path(__file__).resolve().parents[1]
if Path.home() != D / "home" or Path(os.environ["TMPDIR"]) != D / "tmp":
    raise SystemExit("Use .dev/run")
sys.path[:0] = [str(D), str(D.parent)]


async def main(a):
    from contextlib import nullcontext

    from d11 import dual8, hybrid
    from prefill import (
        VIEW,
        ModelSettings,
        SchedulerConfig,
        Trace,
        VLMBatchedEngine,
        _generate_prompt,
        _run_single_test,
    )

    from omlx.custom_kernels.quant_matmul import ane
    from omlx.patches import qwen35_ane_prefill as ap
    from omlx.utils.proc_memory import get_phys_footprint

    path = D / "results/d11" / f"{a.tag}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    config = SchedulerConfig(
        prefill_step_size=a.step,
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
        **hybrid.settings(a.tile, a.kind, a.share),
    )
    e = VLMBatchedEngine(
        str(VIEW),
        trust_remote_code=True,
        model_settings=settings,
        scheduler_config=config,
    )
    t0 = time.perf_counter()
    with hybrid.prepare(a.kind) as plans:
        await e.start()
    try:
        lm = e._adapter._language_model
        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
            del e._adapter._omlx_mtp_depth_seed
        lm._omlx_mtp_depth = 1
        lm._omlx_mtp_depth_fixed = True
        status = ap.qwen35_ane_prefill_status(e._vlm_model)
        meta = dict(
            kind=a.kind,
            layout=plans.report(),
            status=status,
            start_s=time.perf_counter() - t0,
            resident=get_phys_footprint(),
            tile=a.tile,
            share=a.share,
            step=a.step,
        )
        print(meta, flush=True)
        if a.kind != "stock":
            assert status["configured"] and status["dual_ane_layers"] == 0
        for n in a.length:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, n, a.profile)
            for j in range(1 + a.reps):
                for mode in a.modes[:: 1 if j % 2 == 0 else -1]:
                    t = Trace(e)
                    baseline = plans.original() if mode == "mixed" else nullcontext()
                    with (
                        baseline,
                        dual8.audit(mode == "a8") as widths,
                        hybrid.dispatch(mode) as stats,
                    ):
                        r = await _run_single_test(t, ids, a.tokens, n)
                    counts = ane.ane_profile_snapshot()
                    stats["widths"] = dict(widths)
                    if a.kind == "int8" and mode in ("fused", "a8"):
                        assert widths == {
                            8: 30
                            * sum(n // a.tile for n in t.last.benchmark_prefill_chunks)
                        }
                        assert widths[8] == counts["gdn"]["operations"] > 0
                    assert (
                        r["cached_tokens"] == 0 and r["completion_tokens"] == a.tokens
                    )
                    row = dict(
                        **meta,
                        **stats,
                        mode=mode,
                        n=n,
                        profile=a.profile,
                        trial=j,
                        counts=counts,
                        chunks=t.last.benchmark_prefill_chunks,
                        text=t.last.text,
                        sha=hashlib.sha256(t.last.text.encode()).hexdigest(),
                        footprint=get_phys_footprint(),
                        **r,
                    )
                    with path.open("a") as f:
                        print(json.dumps(row), file=f)
                    print(
                        n,
                        j,
                        mode,
                        stats,
                        row["chunks"],
                        [p["operations"] for p in counts.values()],
                        r["processing_tps"],
                        r["ttft_ms"],
                        row["sha"][:9],
                        flush=True,
                    )
    finally:
        await e.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--tile", type=int, default=2048)
    p.add_argument("--step", type=int, default=8192)
    p.add_argument(
        "--kind", choices=["stock", "int8", "fp16", "full", "mixed"], default="full"
    )
    p.add_argument("--length", type=int, nargs="+", default=[2049])
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--share", type=float, default=0.25)
    p.add_argument("--profile", default="code_python")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["gpu", "gdn", "shared", "both", "fused", "mixed", "a8"],
    )
    a = p.parse_args()
    if a.modes is None:
        a.modes = {
            "full": ["gpu", "gdn", "shared", "both"],
            "int8": ["mixed", "fused", "a8"],
            "stock": ["gpu"],
        }.get(a.kind, ["gpu", "fused"])
    if a.kind != "full" and set(a.modes) & {"shared", "both"}:
        p.error("shared expert comparisons require --kind full")
    if not a.tag.isidentifier() or (a.kind == "stock" and a.modes != ["gpu"]):
        p.error("invalid experiment")
    if any(m in ("mixed", "a8") for m in a.modes) and a.kind != "int8":
        p.error("mixed and a8 comparisons require --kind int8")
    asyncio.run(main(a))
