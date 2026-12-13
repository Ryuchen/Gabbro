import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import asyncio
import hashlib
import json
from collections import Counter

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

from omlx.patches.mlx_lm_mtp import batch_generator as bg

events = []
base = bg._DepthController


class Log(base):
    def observe(self, used, accepted, cycle_ms, time_sample=True):
        super().observe(used, accepted, cycle_ms, time_sample)
        events.append(
            [used, accepted, round(cycle_ms, 3), self.cur, time_sample, self.probe_left]
        )


import modes

variants = modes.opts(Log)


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
    out = D / "results" / "d3"
    out.mkdir(exist_ok=True)
    path = out / (a.tag + ".jsonl")
    if path.exists():
        raise ValueError(path)
    await e.start()
    import timers

    timers.init()
    try:
        lm = e._adapter._language_model
        print(bg._resolve_mtp_chain_depth(e._adapter), mx.device_info()["device_name"])
        layer = lm.model.layers[0].mlp
        import inspect

        print(
            type(layer),
            inspect.getfile(type(layer).__call__),
            type(layer.switch_mlp),
            inspect.getfile(type(layer.switch_mlp).__call__),
        )
        if a.extra:
            from candidates import setup

            setup(variants, Log, layer)
        for profile in a.profiles:
            with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)):
                ids = _generate_prompt(e.tokenizer, a.length, profile)
            for j in range(1 + a.reps):
                shift = j % len(a.variants)
                for v in a.variants[shift:] + a.variants[:shift]:
                    events.clear()
                    timers.cycles.clear()
                    if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                        del e._adapter._omlx_mtp_depth_seed
                    kind, depth = v.split("-")
                    fixed = int(depth) if depth.isdigit() else 0
                    bg._DepthController = variants[kind]
                    modes.configure(lm, kind)
                    lm._omlx_mtp_depth = fixed or 3
                    lm._omlx_mtp_depth_fixed = bool(fixed)
                    assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (
                        True,
                        fixed or 3,
                    )
                    t = Trace(e)
                    r = await _run_single_test(t, ids, a.tokens, len(ids))
                    assert not r["cached_tokens"] and r["completion_tokens"] == a.tokens
                    text = t.last.text
                    sha = hashlib.sha256(text.encode()).hexdigest()
                    row = dict(
                        variant=v,
                        profile=profile,
                        trial=j,
                        sha=sha,
                        text=text,
                        prompt_hash=hashlib.sha256(
                            json.dumps(ids).encode()
                        ).hexdigest(),
                        cycles=timers.cycles,
                        events=events,
                        **r,
                    )
                    with path.open("a") as f:
                        print(json.dumps(row, ensure_ascii=False), file=f)
                    print(
                        profile,
                        v,
                        j,
                        sha[:8],
                        r["gen_tps"],
                        r["ttft_ms"],
                        len(text),
                        dict(Counter(ev[0] for ev in events)),
                        events[:6] if not j else "",
                        flush=True,
                    )
    finally:
        print(timers.observed)
        await e.stop()


p = argparse.ArgumentParser()
p.add_argument("tag")
p.add_argument(
    "--profiles",
    nargs="+",
    default=["code_python", "novel_en", "code_mixed", "novel_ja"],
)
p.add_argument("--length", type=int, default=1025)
p.add_argument("--tokens", type=int, default=128)
p.add_argument("--reps", type=int, default=1)
p.add_argument("--variants", nargs="+", default=["auto", "1", "3"])
p.add_argument("--extra", action="store_true")
args = p.parse_args()
if not args.tag.replace("-", "").replace("_", "").isalnum():
    p.error("Use a short name without paths")
asyncio.run(run(args))
