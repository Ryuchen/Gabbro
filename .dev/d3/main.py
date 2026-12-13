import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asyncio, json, statistics, hashlib
from collections import Counter

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / ".dev/tmp/d3-main"))
import omlx

print(omlx.__file__)
assert Path(omlx.__file__).is_relative_to(root / ".dev/tmp/d3-main")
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
    widths[int(state.drafts.size) + 1] += 1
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


def task(name):
    if name == "python":
        src = "\n".join(
            f'def normalize_{field}(row):\n    value = row.get("{field}", "")\n    return value.strip().casefold() if value else ""\n'
            for field in (
                "city",
                "region",
                "account",
                "name",
                "country",
                "state",
                "label",
                "department",
                "team",
                "address",
                "email",
                "channel",
                "unit",
                "tag",
                "language",
                "target",
            )
        )
        return (
            "Return this entire Python module with only one change: rename normalize_city to clean_city. Keep every other character unchanged. No explanation, no markdown.\n\n"
            + src,
            src.replace("normalize_city", "clean_city"),
        )
    src = "\n".join(
        json.dumps(
            dict(
                id=i,
                product=word,
                category="office supplies",
                units=(i * 17) % 97,
                warehouse="Washington DC",
            ),
            ensure_ascii=False,
        )
        for i, word in enumerate(
            "pencil eraser label paper folder binder tape stapler clips notebook pens tags ruler envelope stamp glue keyboard monitor display".split(),
            1,
        )
    )
    return (
        "请完整输出以下 JSONL 数据，仅将第一条商品名 pencil 改为 blue pencil。保留所有空格和换行，不加解释或代码围栏。\n"
        + src,
        src.replace("pencil", "blue pencil"),
    )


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
        assert Path(qmv.__file__).is_relative_to(root / ".dev/tmp/d3-main")
        with (D / "results/d3" / (sys.argv[1] + ".jsonl")).open("x") as out:
            for profile in ["python", "json"]:
                user, answer = task(profile)
                prompt = e._apply_chat_template(
                    [{"role": "user", "content": user}],
                    chat_template_kwargs={"enable_thinking": False},
                )
                ids = e.tokenizer.encode(prompt, add_special_tokens=False)
                for j in range(1 + int(sys.argv[2])):
                    for v in ["main"][:: 1 if j % 2 == 0 else -1]:
                        configure(lm, v)
                        if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
                            del e._adapter._omlx_mtp_depth_seed
                        seen.clear()
                        widths.clear()
                        t = Trace(e)
                        r = await _run_single_test(t, ids, 256, len(ids))
                        assert not r["cached_tokens"] and r["completion_tokens"] == 256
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
                            correct=answer.startswith(text),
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
