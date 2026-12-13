import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asyncio, json, statistics, hashlib
from collections import Counter
from prefill import (
    VIEW,
    D,
    Trace,
    SchedulerConfig,
    ModelSettings,
    VLMBatchedEngine,
    _run_single_test,
    checkpoint,
    mx,
    patch,
)
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches import row_exact_qmv as qmv

seen = Counter()
widths = Counter()
cache = {}
default_plan = qmv._Plan.__init__
original = bg._run_verify_cycle_chain
mode = None


def count(batch, state, **kw):
    widths[int(state.drafts.size) + 1 if state.drafts is not None else -1] += 1
    return original(batch, state, **kw)


def plan(self, linear, x, rows):
    bits, k, n = linear.bits, x.shape[-1], linear.weight.shape[0]
    cond = (
        (bits, k, n)
        in ((5, 2048, 8192), (6, 2048, 8192), (8, 2048, 4096), (8, 4096, 2048))
        and rows in (8, 16)
        and linear.group_size == 64
        and x.dtype == mx.float16
    )
    if mode == "stock" and cond:
        with patch.object(qmv, "get_mlx_device_name", return_value=None):
            default_plan(self, linear, x, rows)
    else:
        default_plan(self, linear, x, rows)
    if cond:
        seen[
            bits, k, n, rows, dict(self.template)["ROWS"], dict(self.template)["RPS"]
        ] += 1


def configure(lm, name):
    global mode
    if mode == name:
        return
    for _, l in lm.named_modules():
        old = l.__dict__.pop("_omlx_row_exact_plans", None)
        if old is not None:
            cache[id(l), mode] = old
        cached = cache.get((id(l), name))
        if cached is not None:
            l.__dict__["_omlx_row_exact_plans"] = cached
    mode = name


async def run():
    checkpoint(VIEW)
    e = VLMBatchedEngine(
        str(VIEW),
        trust_remote_code=True,
        model_settings=ModelSettings(
            mtp_enabled=True,
            activation_fp16_enabled=True,
            qwen4_ple_ssd_offload=True,
            trust_remote_code=True,
        ),
        scheduler_config=SchedulerConfig(
            prefill_step_size=2048,
            max_num_seqs=1,
            completion_batch_size=1,
            prefill_speed_priority=True,
            decode_fairness=False,
        ),
    )
    await e.start()
    try:
        lm = e._adapter._language_model
        bg._run_verify_cycle_chain = count
        qmv._Plan.__init__ = plan
        with (D / "results/d3" / (sys.argv[1] + ".jsonl")).open("x") as out:
            from prefill import UUID, _generate_prompt

            for profile in ["code_python"]:
                with patch(
                    "omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42)
                ):
                    ids = _generate_prompt(e.tokenizer, 1025, profile)
                for j in range(1 + int(sys.argv[2])):
                    for v in ["stock", "tile"][:: 1 if j % 2 == 0 else -1]:
                        configure(lm, v)
                        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                            del e._adapter._omlx_mtp_depth_seed
                        lm._omlx_mtp_depth = 1
                        lm._omlx_mtp_depth_fixed = True
                        assert bg._resolve_mtp_chain_depth(e._adapter)[:2] == (True, 1)
                        assert bg._mtp_depth_fixed(e._adapter)
                        seen.clear()
                        widths.clear()
                        t = Trace(e)
                        r = await _run_single_test(t, ids, 128, len(ids))
                        assert not r["cached_tokens"] and r["completion_tokens"] == 128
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
                            correct=None,
                            widths=widths,
                            **r,
                        )
                        print(json.dumps(row), file=out, flush=True)
                        print(
                            profile,
                            v,
                            j,
                            sha[:8],
                            r["gen_tps"],
                            row["correct"],
                            widths,
                            seen,
                        )
    finally:
        await e.stop()


asyncio.run(run())
