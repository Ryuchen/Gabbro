"""Isolated single-request Qwen4 decode experiments. Run from the checkout."""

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
if Path.home() != D / "home" or sys.prefix != str(D.parent / ".venv"):
    raise SystemExit("Run with .dev/run python .dev/d8/run.py")
sys.path.insert(0, str(D.parent))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import mlx.core as mx
from omlx._torch_stub import install

install()
from omlx.admin.benchmark import _generate_prompt, _run_single_test
from omlx.engine.vlm import VLMBatchedEngine
from omlx.model_settings import ModelSettings
from omlx.scheduler import SchedulerConfig
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from controller import Controller
from layers import Layers


class Trace:
    def __init__(self, engine):
        self.engine = engine

    async def stream_generate(self, **kwargs):
        async for part in self.engine.stream_generate(**kwargs):
            self.last = part
            yield part


def configure(e):
    lm = e._adapter._language_model
    if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
        del e._adapter._omlx_mtp_depth_seed
    lm._omlx_mtp_depth = 1
    lm._omlx_mtp_depth_fixed = True
    assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (True, 1)
    assert bg._mtp_depth_fixed(e._adapter)


def questions():
    yield (
        "zh",
        "只返回 JSON 整数数组，按升序列出 1 至 18（含）每个整数的平方。不加 Markdown 或解释。",
    )
    yield (
        "copy",
        "Copy the following text exactly without additional explanation.\n"
        + ("Orchid maple river quick sand glass rain lake pine wind. " * 8),
    )
    yield "short", "Answer with just the English name of the planet we live on."


async def run(a):
    view = D / "checkpoints" / "Qwen4-35B-A3B-oQ3e-mtp"
    if not (view / "config.json").is_file():
        raise ValueError(view)
    path = D / "results" / "d8" / (a.tag + ".jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and not a.prompt:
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
        str(view),
        trust_remote_code=True,
        model_settings=settings,
        scheduler_config=config,
    )
    await e.start()
    controller = Controller()
    layers = Layers(e)
    verify = bg._run_verify_cycle_chain
    cycles = []
    initialized = False

    def measure(b, s, **kw):
        nonlocal initialized
        # First-use kernel self-checks force evaluation and detach the MLX graph.
        initialize = not initialized and s.drafts.size == 1
        if initialize:
            layers.select("plain")
        start = time.perf_counter()
        cpu = time.thread_time()
        if mode == "native":
            if kw:
                raise ValueError("Shared verify is unsupported")
            controller.run(b, s)
        else:
            verify(b, s, **kw)
        if initialize:
            initialized = True
            layers.select("graph" if mode == "native" else mode)
        cycles.append(
            (
                (time.perf_counter() - start) * 1000,
                (time.thread_time() - cpu) * 1000,
                [z[0] for z in s.queue],
            )
        )

    bg._run_verify_cycle_chain = measure

    def select(m):
        controller.close()
        controller.starts = 0
        layers.select("graph" if m == "native" else m)
        configure(e)
        cycles.clear()

    def save(name, j, text, metrics):
        sha = hashlib.sha256(text.encode()).hexdigest()
        row = dict(
            starts=controller.starts,
            profile=name,
            mode=mode,
            trial=j,
            sha=sha,
            cycles=cycles,
            graph=layers.summary(),
            **metrics,
        )
        with path.open("a") as f:
            print(json.dumps(row), file=f)
        print(
            name,
            mode,
            j,
            sha[:8],
            metrics.get("gen_tps"),
            len(cycles),
            row["graph"],
            flush=True,
        )

    try:
        if mx.device_info()["device_name"] != "Apple M1 Max":
            raise RuntimeError("This prototype targets the M1 Max")
        if not a.prompt:
            for profile in a.profiles:
                with patch(
                    "omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)
                ):
                    ids = _generate_prompt(e.tokenizer, a.length, profile)
                for j in range(1 + a.reps):
                    variants = a.variants[:: 1 if j % 2 == 0 else -1]
                    for mode in variants:
                        if mode == "check" and j:
                            continue
                        select(mode)
                        t = Trace(e)
                        n = 12 if mode == "check" else a.tokens
                        r = await _run_single_test(t, ids, n, len(ids))
                        assert r["completion_tokens"] == n and r["cached_tokens"] == 0
                        assert controller.loop is None
                        if mode == "native":
                            assert controller.starts == 1
                        save(profile, j, t.last.text, r)
        if a.prompt or a.chat_test:
            prompts = [("prompt", a.prompt)] if a.prompt else questions()
            for name, p in prompts:
                text = e._apply_chat_template(
                    [{"role": "user", "content": p}],
                    chat_template_kwargs={"enable_thinking": False},
                )
                expected = None
                for mode in ["native"] if a.prompt else ["plain", "native"]:
                    select(mode)
                    pieces = []
                    async for part in e.stream_generate(
                        prompt=text,
                        max_tokens=a.tokens,
                        temperature=0,
                        top_p=1.0,
                        skip_cache_store=True,
                        benchmark_trace=True,
                    ):
                        pieces.append(part.new_text)
                        if a.prompt:
                            print(part.new_text, end="", flush=True)
                    if a.prompt:
                        print()
                        print(
                            "Native loops",
                            controller.starts,
                            "cycles",
                            len(cycles),
                            "graph reuses",
                            layers.summary().get("reused", 0),
                            "finish",
                            part.finish_reason,
                            file=sys.stderr,
                        )
                    else:
                        actual = (
                            part.text,
                            part.completion_tokens,
                            part.finish_reason,
                            [z[2] for z in cycles],
                        )
                        if expected is not None:
                            assert expected == actual, (name, expected[:3], actual[:3])
                        expected = actual
                        save(
                            name,
                            -1,
                            part.text,
                            dict(
                                completion_tokens=part.completion_tokens,
                                reason=part.finish_reason,
                                parts=len(pieces),
                            ),
                        )
    finally:
        bg._run_verify_cycle_chain = verify
        controller.close()
        layers.select("plain")
        await e.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", nargs="?", default="run")
    p.add_argument("--profiles", nargs="*", default=["code_python", "novel_en"])
    p.add_argument("--length", type=int, default=1025)
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument(
        "--variants",
        nargs="+",
        choices=["plain", "check", "graph", "native"],
        default=["plain", "check", "graph", "native"],
    )
    p.add_argument("--prompt")
    p.add_argument("--chat-test", action="store_true")
    a = p.parse_args()
    if (
        not a.tag.replace("-", "").replace("_", "").isalnum()
        or a.tokens < 3
        or a.reps < 0
    ):
        p.error("Invalid tag or test size")
    asyncio.run(run(a))
