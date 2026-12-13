"""Local Qwen4 single-request prefill probe. Run with .dev/run python .dev/prefill.py."""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

D = Path(__file__).resolve().parent
ROOT = D.parent
EXTERNAL = Path("/Volumes/T1000/models/mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
VIEW = D / "checkpoints" / EXTERNAL.name
if Path.home() != D / "home" or Path(sys.prefix) != ROOT / ".venv":
    raise SystemExit("Use .dev/run python .dev/prefill.py")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(ROOT))

import mlx.core as mx
from omlx._torch_stub import install

install()
from omlx.admin.benchmark import _generate_prompt, _run_single_test
from omlx.custom_kernels import native_kernel_status
from omlx.engine.vlm import VLMBatchedEngine
from omlx.engine_core import AsyncEngineCore, EngineConfig
from omlx.model_settings import ModelSettings, is_qwen4_exp_model_type
from omlx.scheduler import Scheduler, SchedulerConfig


class Trace:
    def __init__(self, engine):
        self.engine = engine

    async def stream_generate(self, **kwargs):
        async for part in self.engine.stream_generate(**kwargs):
            self.last = part
            yield part


async def tiny(config):
    from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config
    from mlx_vlm.models.qwen4_exp import Model
    from omlx.models.vlm import VLMModelAdapter
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(42)
    model = Model(_tiny_config())
    mx.eval(model.parameters())
    vocab = {f"w{i}": i for i in range(64)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="w0")),
        eos_token="w1",
        unk_token="w0",
    )
    v = VLMBatchedEngine("tiny-qwen4")
    v._vlm_model = model
    v._tokenizer = tokenizer
    v._adapter = VLMModelAdapter(model)
    v._engine = AsyncEngineCore(
        v._adapter,
        tokenizer,
        EngineConfig(model_name="tiny-qwen4", scheduler_config=config),
    )
    await v._engine.engine.start()
    v._loaded = True
    return v


def check_external(path, verify):
    manifest = json.loads((D / "config/oq3e-manifest.json").read_text())
    problems = []
    missing_bytes = 0
    for name, info in manifest["files"].items():
        if name in {".gitattributes", "README.md", "oq_imatrix_report.json"}:
            continue
        file = path / name
        size = info["size"]
        if not file.is_file() or file.resolve() not in {path / name, EXTERNAL / name}:
            problems.append(f"Missing regular file: {name}")
            missing_bytes += size
            continue
        if file.stat().st_size != size:
            problems.append(f"Size mismatch: {name} (expected {size})")
            continue
        if info["sha256"]:
            if not verify and name.endswith(".safetensors"):
                continue
            with file.open("rb") as stream:
                matches = (
                    hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]
                )
        else:
            matches = (
                hashlib.sha1(f"blob {size}\0".encode() + file.read_bytes()).hexdigest()
                == info["git"]
            )
        if not matches:
            problems.append(f"Hash mismatch: {name}")
        elif verify and name.endswith(".safetensors"):
            print(f"SHA-256 OK: {name}", flush=True)
    if problems:
        raise SystemExit(
            "\n".join(
                problems
                + [
                    f"Missing files total {missing_bytes / 1e9:.3f} GB. Checkpoint not ready."
                ]
            )
        )
    print(f"Checked against mlx-community/{path.name} @ {manifest['revision'][:12]}")


def checkpoint(path, verify=False):
    if path in {EXTERNAL, VIEW}:
        check_external(path, verify)
    elif not path.is_relative_to(ROOT):
        raise SystemExit(
            "Use the configured external model or a model in this checkout."
        )
    elif verify:
        raise SystemExit(
            "Full hash checks are only available for the configured external model."
        )
    for f in ("config.json", "tokenizer_config.json", "model.safetensors.index.json"):
        if not (path / f).is_file():
            raise SystemExit(f"Missing {path / f}")
    if not is_qwen4_exp_model_type(
        json.loads((path / "config.json").read_text())["model_type"]
    ):
        raise SystemExit("Expected Qwen4.")
    idx = json.loads((path / "model.safetensors.index.json").read_text())
    shards = set(idx["weight_map"].values())
    if not shards:
        raise SystemExit("Empty weight index")
    for name in sorted(shards):
        f = (path / name).resolve()
        if (
            (not f.is_relative_to(path) and not (path == VIEW and f.parent == EXTERNAL))
            or not f.is_file()
            or f.stat().st_size < 16
        ):
            raise SystemExit(f"Missing or invalid model shard: {f}")
        with f.open("rb") as stream:
            n = int.from_bytes(stream.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise SystemExit(f"Invalid safetensors header: {name}")
            header = json.loads(stream.read(n))
            end = max(
                v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"
            )
            if end + n + 8 != f.stat().st_size:
                raise SystemExit(f"Incomplete model shard: {name}")
    print(f"Checkpoint: {len(shards)} indexed shards, sizes checked.")


async def probe(args):
    config = SchedulerConfig(
        prefill_step_size=args.step or 2048,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    override = (
        patch.object(Scheduler, "_detect_qwen35_prefill_floor", return_value=0)
        if args.step
        else nullcontext()
    )
    with override:
        if args.smoke:
            engine = await tiny(config)
        else:
            settings = ModelSettings(
                mtp_enabled=True,
                activation_fp16_enabled=True,
                qwen4_ple_ssd_offload=not args.resident,
                trust_remote_code=args.trust_remote_code,
            )
            engine = VLMBatchedEngine(
                str(args.model),
                trust_remote_code=args.trust_remote_code,
                model_settings=settings,
                scheduler_config=config,
            )
            await engine.start()
    try:
        outdir = D / "results" / ("tune" if args.tag else "")
        outdir.mkdir(parents=True, exist_ok=True)
        label = args.tag or ("smoke" if args.smoke else "qwen4")
        log = (
            outdir
            / f"{label}-{'sweep' if args.sweep else args.step}-{time.time_ns()}.jsonl"
        )
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        from omlx.patches.mlx_lm_mtp import is_mtp_active

        scheduler = engine._engine.engine.scheduler
        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        lm = engine._adapter._language_model
        print(
            "runtime",
            engine._adapter.model_type,
            type(lm).__name__,
            "chain",
            bg._resolve_mtp_chain_depth(engine._adapter),
            "gather ahead",
            engine._adapter.ple_gathers_ahead(),
        )
        from omlx.patches import qwen35_moe_weighted_sum as mws

        if args.inspect:
            if hasattr(mws, "_affine_blocks"):
                original_blocks = mws._affine_blocks

                def traced_blocks(*a):
                    result = original_blocks(*a)
                    if result is not None and not getattr(
                        traced_blocks, "noted", False
                    ):
                        print("Routed affine blocks", a[-1].size, result[-1])
                        traced_blocks.noted = True
                    return result

                mws._affine_blocks = traced_blocks
            orig = mws._native_switch_weighted_sum

            def wrapped(sw, x, inds, *a, **k):
                if not getattr(wrapped, "noted", False):
                    for proj in ("gate_up_proj", "gate_proj", "down_proj"):
                        layer = getattr(sw, proj, None)
                        if layer is not None:
                            print(
                                "expert",
                                proj,
                                type(layer).__module__,
                                type(layer).__name__,
                                layer.weight.shape,
                                layer.bits,
                                layer.scales.dtype,
                                "in",
                                x.shape,
                                x.dtype,
                                "idx",
                                inds.shape,
                            )
                    wrapped.noted = True
                return orig(sw, x, inds, *a, **k)

            mws._native_switch_weighted_sum = wrapped
        steps = args.depths or args.sweep or [args.step]
        print(
            f"MTP active={is_mtp_active()}, floor={scheduler._qwen35_prefill_floor}, wide={scheduler._qwen4_wide_prefill_step}, steps={steps}",
            flush=True,
        )
        for idx_len, length in enumerate(args.lengths):
            if args.profiles:
                args.corpus = args.profiles[idx_len]
            if args.smoke:
                ids = [2 + i % 40 for i in range(length)]
            else:
                with patch(
                    "omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)
                ):
                    ids = _generate_prompt(engine.tokenizer, length, args.corpus)
            trials = {step: [] for step in steps}
            for j in range(args.repeats + 1):
                offset = (j * ((len(steps) + 1) // 2)) % len(steps)
                order = steps[offset:] + steps[:offset]
                for variant in order:
                    step = args.step if args.depths else variant
                    if args.depths:
                        lm._omlx_mtp_depth = variant or 3
                        lm._omlx_mtp_depth_fixed = bool(variant)
                        if hasattr(engine._adapter, "_omlx_mtp_depth_seed"):
                            del engine._adapter._omlx_mtp_depth_seed
                        assert bg._resolve_mtp_chain_depth(engine._adapter)[:2] == (
                            True,
                            variant or 3,
                        )
                        assert bg._mtp_depth_fixed(engine._adapter) == bool(variant)
                    if args.sweep:
                        scheduler.config.prefill_step_size = step
                    trace = Trace(engine)
                    result = await _run_single_test(trace, ids, args.tokens, length)
                    chunks = trace.last.benchmark_prefill_chunks
                    if (
                        result["cached_tokens"]
                        or result["completion_tokens"] != args.tokens
                        or not result["gen_tps"]
                        or not chunks
                        or not result["processing_tps"]
                    ):
                        raise RuntimeError(f"Invalid trial: {result}, chunks={chunks}")
                    if sum(chunks) != length - 1:
                        raise RuntimeError(f"Unexpected prefill length: {chunks}")
                    requested = trace.last.benchmark_requested_steps
                    if step and (
                        not requested
                        or set(requested) != {step}
                        or max(chunks) != min(step, length - 1)
                    ):
                        raise RuntimeError(
                            f"Requested {step} but observed {requested} / {chunks}"
                        )
                    row = dict(
                        revision=revision,
                        tag=args.tag,
                        corpus=args.corpus,
                        mtp_fixed=variant if args.depths else 0,
                        gather_ahead=engine._adapter.ple_gathers_ahead(),
                        response_hash=hashlib.sha256(
                            trace.last.text.encode()
                        ).hexdigest(),
                        mtp_active=is_mtp_active(),
                        scheduler_floor=scheduler._qwen35_prefill_floor,
                        chip=mx.device_info()["device_name"],
                        model=engine.model_name,
                        smoke=args.smoke,
                        ple="n/a"
                        if args.smoke
                        else ("resident" if args.resident else "mmap"),
                        step=step or "stock",
                        actual_chunks=chunks,
                        requested_steps=trace.last.benchmark_requested_steps,
                        prompt_hash=hashlib.sha256(
                            json.dumps(ids).encode()
                        ).hexdigest(),
                        trial=j,
                        warmup=j == 0,
                        **result,
                    )
                    with log.open("a") as f:
                        print(json.dumps(row), file=f)
                    print(
                        f"variant={variant} step={step}, {length} tokens, trial {j}, chunks={chunks}, PP={result['processing_tps']} tok/s, TTFT={result['ttft_ms']} ms, TG={result['gen_tps']} tok/s",
                        flush=True,
                    )
                    if j:
                        trials[variant].append(result)
            for step, measured in trials.items():
                med = [
                    statistics.median(r[k] for r in measured)
                    for k in ("processing_tps", "ttft_ms", "gen_tps")
                ]
                print(
                    f"{length} step={step}, median PP={med[0]:.1f} tok/s, TTFT={med[1]:.1f} ms, TG={med[2]:.1f} tok/s"
                )
        print(log.relative_to(ROOT))
    finally:
        await engine.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        type=Path,
        default=VIEW,
    )
    p.add_argument(
        "--step",
        type=int,
        help="Override the model floor inside this process. Omit for stock behavior.",
    )
    p.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Use a synthetic 2-layer Qwen4. Timings are not meaningful.",
    )
    p.add_argument(
        "--resident",
        action="store_true",
        help="Keep PLE in RAM. Default uses SSD mmap.",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Permit execution of model-supplied Python only after review.",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify indexed local shard lengths without loading the model.",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Like --check, also hash every weight shard against the pinned oQ3e manifest.",
    )
    p.add_argument(
        "--sweep",
        type=int,
        nargs="+",
        help="Rotate multiple step sizes on the same loaded model.",
    )
    p.add_argument("--tag", help="Name a tuning run in .dev/results/tune/")
    p.add_argument("--profiles", nargs="+")
    p.add_argument("--depths", type=int, nargs="+")
    p.add_argument("--corpus", default="code_python")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if a.tag and not a.tag.replace("-", "").replace("_", "").isalnum():
        p.error("Use a short name without paths")
    if a.profiles and len(a.profiles) != len(a.lengths):
        p.error("Provide one profile per input length")
    if a.tokens < 16:
        p.error("Use at least 16 completion tokens to measure generation")
    if a.depths:
        if (
            a.smoke
            or len(set(a.depths)) != len(a.depths)
            or a.sweep
            or max(a.depths) > 8
            or min(a.depths) < 0
        ):
            p.error("Choose MTP depths 0 (adaptive) to 8, without --sweep")
    if a.sweep:
        if a.step is not None or len(set(a.sweep)) != len(a.sweep) or min(a.sweep) < 1:
            p.error("Use unique positive --sweep sizes without --step")
        a.step = a.sweep[0]
    if a.smoke:
        a.lengths = [96]
        a.repeats = 1
        if a.step is None:
            a.step = 32
    else:
        a.model = a.model.resolve()
        checkpoint(a.model, a.verify)
        if a.check or a.verify:
            sys.exit(0)
    if a.repeats < 1 or (a.step is not None and a.step < 1) or min(a.lengths) < 2:
        p.error("Positive step and repeats, length >= 2 required.")
    unavailable = [k for k, v in native_kernel_status().items() if not v["available"]]
    if unavailable:
        raise SystemExit(f"Missing native extensions: {unavailable}")
    asyncio.run(probe(a))
