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
    raise SystemExit("Run with .dev/run python .dev/d9/run.py")
sys.path.insert(0, str(D / "d8"))
sys.path.insert(0, str(D))
sys.path.insert(0, str(D.parent))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


NATIVE = ("native", "combo", "gdn", "moe", "all", "tuned", "q3")
AUDITS = ("audit", "routing", "audit_all", "audit_tuned", "audit_q3")
HYPER = (
    "audit",
    "fused",
    "combo",
    "all",
    "audit_all",
    "tuned",
    "q3",
    "audit_tuned",
    "audit_q3",
)
ROUTER = (
    "routing",
    "moe",
    "all",
    "audit_all",
    "tuned",
    "q3",
    "audit_tuned",
    "audit_q3",
)


class Trace:
    def __init__(self, engine):
        self.engine = engine

    async def stream_generate(self, **kwargs):
        async for part in self.engine.stream_generate(**kwargs):
            self.last = part
            yield part


def configure(e, bg):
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
    import mlx.core as mx

    from omlx._torch_stub import install

    install()
    from controller import Controller
    from d11 import dual8, hybrid
    from hyper import Hyper
    from layers import Layers
    from mixed import Fusion
    from q3_layout import Plans
    from router import Router

    from omlx.admin.benchmark import _generate_prompt, _run_single_test
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.model_settings import ModelSettings
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.scheduler import SchedulerConfig

    view = D / "checkpoints" / "Qwen4-35B-A3B-oQ3e-mtp"
    if not (view / "config.json").is_file():
        raise ValueError(view)
    path = D / "results" / "d9" / (a.tag + ".jsonl")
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
        **(hybrid.settings(2048, a.ane) if a.ane else {}),
    )
    e = VLMBatchedEngine(
        str(view),
        trust_remote_code=True,
        model_settings=settings,
        scheduler_config=config,
    )
    with hybrid.prepare(a.ane) as plans:
        await e.start()
    layout = plans.report()
    controller = Controller()
    graphs = {name: Layers(e) for name in NATIVE}
    fusion = Fusion(e)
    hyper = Hyper()
    router = Router()
    packed = Plans()
    ready = set()
    layers = graphs["native"]
    verify = bg._run_verify_cycle_chain
    cycles = []

    def measure(b, s, **kw):
        # First-use kernel self-checks force evaluation and detach the MLX graph.
        draft_size = s.drafts.size
        copied = bool(s.copy_drafts)
        initialize = mode not in ready and draft_size == 1
        if initialize:
            layers.select("plain")
        start = time.perf_counter()
        cpu = time.thread_time()
        if mode in NATIVE:
            if kw:
                raise ValueError("Shared verify is unsupported")
            controller.run(b, s)
        else:
            verify(b, s, **kw)
        if initialize:
            ready.add(mode)
            layers.select("graph" if mode in NATIVE else "plain")
        cycles.append(
            (
                (time.perf_counter() - start) * 1000,
                (time.thread_time() - cpu) * 1000,
                [z[0] for z in s.queue],
                draft_size,
                copied,
            )
        )

    bg._run_verify_cycle_chain = measure

    def select(m):
        nonlocal layers
        hyper.tuned = m in ("tuned", "q3", "audit_tuned", "audit_q3")
        router.packed = packed if m in ("q3", "audit_q3") else None
        router.groups = 16 if hyper.tuned else 32
        fusion.select(
            m not in ("plain", "native"),
            m in ("audit", "audit_all", "audit_tuned", "audit_q3"),
        )
        router.select(
            m in ROUTER, m in ("routing", "audit_all", "audit_tuned", "audit_q3")
        )
        hyper.select(m in HYPER, m in ("audit", "audit_all", "audit_tuned", "audit_q3"))
        controller.close()
        controller.starts = 0
        layers = graphs.get(m, graphs["native"])
        layers.select("graph" if m in NATIVE else "plain")
        configure(e, bg)
        cycles.clear()

    def save(name, j, text, metrics):
        assert not hyper.h._FAILURE_LOGGED and not hyper.bad
        sha = hashlib.sha256(text.encode()).hexdigest()
        row = dict(
            starts=controller.starts,
            profile=name,
            mode=mode,
            trial=j,
            sha=sha,
            cycles=cycles,
            graph={
                **layers.summary(),
                **fusion.count,
                "router_calls": router.count,
                "hc_checked": hyper.count,
                "hc_up_calls": hyper.up_calls,
                "router_simdgroups": router.groups,
                "packed_bytes": packed.nbytes,
                "pack_s": packed.seconds,
                "packed_layers": len(packed.items),
                "q3_active": router.packed is not None,
                "hc_tuned": hyper.tuned,
                "hc_active": hyper.h._kernel_up_mix == hyper.run_up,
            },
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
                        if mode in AUDITS and j:
                            continue
                        select(mode)
                        t = Trace(e)
                        n = 12 if mode in AUDITS else a.tokens
                        with dual8.audit(a.ane == "int8-a8") as widths:
                            r = await _run_single_test(t, ids, n, len(ids))
                        if a.ane:
                            profile_counts = ane.ane_profile_snapshot()
                            r["ane_precision"] = a.ane
                            r["ane_profile"] = profile_counts
                            r["gpu_bits"] = dict(widths)
                            r["layout"] = layout
                            if a.ane in ("int8", "int8-a8"):
                                assert (
                                    set(widths) <= {8}
                                    and widths[8] == profile_counts["gdn"]["operations"]
                                )
                            r["chunks"] = t.last.benchmark_prefill_chunks
                            assert profile_counts["gdn"]["operations"] == 30 * sum(
                                chunk // 2048 for chunk in r["chunks"]
                            )
                        assert r["completion_tokens"] == n and r["cached_tokens"] == 0
                        assert controller.loop is None
                        if mode in ("routing", "audit_all", "audit_tuned", "audit_q3"):
                            assert router.count == 40 * len(cycles), router.count
                        if mode in ("audit", "audit_all", "audit_tuned", "audit_q3"):
                            assert not hyper.bad and not hyper.h._FAILURE_LOGGED, (
                                hyper.bad[:5]
                            )
                            assert fusion.count["equal"] == 23 * len(
                                cycles
                            ) and hyper.count >= 158 * len(cycles), (
                                fusion.count,
                                hyper.count,
                                len(cycles),
                            )
                        if mode in NATIVE:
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
                for mode in [a.chat_mode] if a.prompt else ["plain", a.chat_mode]:
                    select(mode)
                    pieces = []
                    with dual8.audit(a.ane == "int8-a8"):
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
                            "Mode",
                            mode,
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
        fusion.select(False)
        router.select(False)
        hyper.select(False)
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
        choices=["plain", "fused", *NATIVE, *AUDITS],
        default=["audit_all", "gdn", "all"],
    )
    p.add_argument(
        "--ane",
        choices=["int8", "int8-a8", "mixed", "fp16"],
        help="Single-ANE GDN prefill for full 2048-token tiles",
    )
    p.add_argument("--prompt")
    p.add_argument("--chat-mode", choices=NATIVE, default="all")
    p.add_argument("--chat-test", action="store_true")
    a = p.parse_args()
    if (
        not a.tag.replace("-", "").replace("_", "").isalnum()
        or a.tokens < 3
        or a.reps < 0
    ):
        p.error("Invalid tag or test size")
    asyncio.run(run(a))
