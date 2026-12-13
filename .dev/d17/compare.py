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
assert Path.home() == D / "home"
mode = sys.argv[1]
assert mode in ("main", "opt")
root = D / "d17/base" if mode == "main" else D.parent
sys.path[:0] = [str(root), str(D), str(D / "d9"), str(D / "d8")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
out = D / "results/d17"
tag = sys.argv[2]
assert tag.isidentifier()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def write(kind, record):
    with (out / f"{tag}-{kind}.jsonl").open("a") as f:
        print(json.dumps(record, ensure_ascii=False), file=f)


class Monitor:
    def __init__(self, engine, native):
        self.engine = engine
        self.native = native
        self.records = []

    async def stream_generate(self, **kwargs):
        async for part in self.engine.stream_generate(**kwargs):
            self.last = part
            yield part

    async def chat(self, messages, **kwargs):
        self.native.reset()
        extras = {}
        if mode == "opt":
            from omlx.custom_kernels.quant_matmul import ane

            ane.ane_profile_set_enabled(True)
            ane.ane_profile_reset()
        t = time.perf_counter()
        try:
            response = await self.engine.chat(
                messages=messages, skip_cache_store=True, **kwargs
            )
            elapsed = time.perf_counter() - t
        finally:
            if mode == "opt":
                ane.ane_profile_set_enabled(False)
        if mode == "opt":
            c = ane.ane_profile_snapshot()["gdn"]
            extras["ops"] = int(c["operations"])
        self.records.append(
            dict(
                prompt=digest(messages),
                elapsed=elapsed,
                **extras,
                cached=response.cached_tokens,
                **self.native.info(),
            )
        )
        return response


class Default:
    def reset(self):
        pass

    def info(self):
        return dict(starts=0)

    def close(self):
        pass


async def main():
    from omlx._torch_stub import install

    install()
    from d11 import hybrid

    import omlx
    from omlx.admin.benchmark import _generate_prompt, _run_single_test
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.eval.arc import ARCChallengeBenchmark
    from omlx.eval.cmmlu import CMMLUBenchmark
    from omlx.eval.mmlu import MMLUBenchmark
    from omlx.model_settings import ModelSettings
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.scheduler import SchedulerConfig

    print("source", omlx.__file__, ane.__file__)
    assert Path(omlx.__file__).resolve().parent == root / "omlx"
    assert not list(out.glob(tag + "-*.jsonl"))
    cfg = SchedulerConfig(
        prefill_step_size=4096,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    extra = hybrid.settings(2048, "mixed") if mode == "opt" else {}
    settings = ModelSettings(
        mtp_enabled=True,
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
        **extra,
    )
    view = D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"
    e = VLMBatchedEngine(
        str(view), trust_remote_code=True, model_settings=settings, scheduler_config=cfg
    )
    if mode == "opt":
        with hybrid.prepare("mixed"):
            await e.start()
    else:
        await e.start()
    native = Default()
    try:
        lm = e._adapter._language_model
        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
            del e._adapter._omlx_mtp_depth_seed
        lm._omlx_mtp_depth = 1
        lm._omlx_mtp_depth_fixed = True
        assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (
            True,
            1,
        ) and bg._mtp_depth_fixed(e._adapter)
        if mode == "opt":
            from accelerated import Accelerated

            native = await asyncio.get_running_loop().run_in_executor(
                e._engine._mlx_executor, Accelerated, e, lm
            )
        print("loaded", mode, flush=True)

        async def speed(profile, n, trial):
            with patch(
                "omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42 + trial)
            ):
                ids = _generate_prompt(e.tokenizer, n, profile)
            t = Monitor(e, native)
            native.reset()
            tok = 32 if trial == 0 else 128
            r = await _run_single_test(t, ids, tok, n)
            c = ane.ane_profile_snapshot()["gdn"]
            chunks = t.last.benchmark_prefill_chunks
            record = dict(
                **r,
                **native.info(),
                profile=profile,
                trial=trial,
                n=n,
                prompt=digest(ids),
                sha=digest(t.last.text),
                chunks=chunks,
                ops=c["operations"],
                cpu_ms=c["cpu_matmul_ns"] / 1e6,
                gpu_ms=c["gpu_qmm_ns"] / 1e6,
                ane_ms=c["ane0_eval_ns"] / 1e6,
            )
            write("speed", record)
            print(
                "speed",
                trial,
                profile,
                n,
                r["processing_tps"],
                r["ttft_ms"],
                r["gen_tps"],
                record["ops"],
                record["starts"],
                chunks,
                flush=True,
            )
            assert not r["cached_tokens"] and r["completion_tokens"] == tok
            if mode == "opt":
                assert record["starts"] == 1 and c["operations"] == 30 * sum(
                    a // 2048 for a in chunks
                )
                if c["operations"]:
                    assert min(record[k] for k in ("cpu_ms", "gpu_ms", "ane_ms")) > 0

        await speed("code_python", 2049, 0)

        async def evaluate(bench, items, num, kind="qa"):
            t = Monitor(e, native)

            async def progress(i, total, bench=bench):
                if i % 10 == 0 or i == total:
                    print(bench.name, i, total, flush=True)

            r = await bench.run(
                t, items, on_progress=progress, batch_size=1, enable_thinking=False
            )
            assert (
                len(items) == num == len(t.records) == len(r.question_results)
                and not r.thinking_used
            )
            for i, (item, res, rec) in enumerate(
                zip(items, r.question_results, t.records, strict=True)
            ):
                assert res.prompt_tokens > 0 and res.completion_tokens > 0
                write(
                    kind,
                    dict(
                        **rec,
                        dataset=bench.name,
                        index=i,
                        subject=res.category,
                        expected=res.expected,
                        predicted=res.predicted,
                        correct=res.correct,
                        n=res.prompt_tokens,
                        tok=res.completion_tokens,
                        finish=res.finish_reason,
                        sha=digest(res.raw_response),
                        item=digest(item),
                    ),
                )
            print(
                "score",
                bench.name,
                r.correct_count,
                r.total_questions,
                r.time_seconds,
                flush=True,
            )

        if "longonly" not in sys.argv and "speedonly" not in sys.argv:
            for cls, num in [
                (CMMLUBenchmark, 80),
                (MMLUBenchmark, 70),
                (ARCChallengeBenchmark, 50),
            ]:
                bench = cls()
                items = await bench.load_dataset(sample_size=num)
                await evaluate(bench, items, num)
        if "qaonly" not in sys.argv and "longonly" not in sys.argv:
            seq = [("code_python", 1024), ("code_python", 4096), ("novel_en", 4096)]
            for j in (1, 2, 3):
                for profile, n in seq[j - 1 :] + seq[: j - 1]:
                    await speed(profile, n, j)

        if "longonly" in sys.argv or (mode == "opt" and len(sys.argv) == 3):
            bench = MMLUBenchmark()
            used = {digest(item) for item in await bench.load_dataset(sample_size=70)}
            pool = await bench.load_dataset()
            extra = []
            for subject in ("high_school_european_history", "high_school_us_history"):
                candidates = [
                    i for i in pool if i["subject"] == subject and digest(i) not in used
                ]
                candidates.sort(
                    key=lambda i: len(bench.format_prompt(i)[0]["content"]),
                    reverse=True,
                )
                extra.extend(candidates[:5])
            await evaluate(bench, extra, 10, "long")
        if "longonly" in sys.argv and mode == "main":
            for cls, num in [
                (CMMLUBenchmark, 80),
                (MMLUBenchmark, 70),
                (ARCChallengeBenchmark, 50),
            ]:
                bench = cls()
                items = await bench.load_dataset(sample_size=num)
                await evaluate(bench, items[:: num // 10], 10, "repeat")
    finally:
        native.close()
        await e.stop()


if __name__ == "__main__":
    asyncio.run(main())
