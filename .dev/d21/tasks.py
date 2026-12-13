import asyncio
import hashlib
import json
import re
import sys
import time
from statistics import median

from common20 import D, save
from control import mode_context
from engine import (
    ModelSettings,
    SchedulerConfig,
    Trace,
    VLMBatchedEngine,
    _run_single_test,
    ids,
)

from omlx.eval.cmmlu import CMMLUBenchmark

out = D / "results/d21"
tools = [
    dict(
        type="function",
        function=dict(
            name="read_benchmark",
            description="读取本地 D20 的指定运行模式的三次 Python 生成速度原始数据。",
            parameters=dict(
                type="object",
                properties=dict(
                    mode=dict(type="string", enum=["base", "both", "paired"])
                ),
                required=["mode"],
                additionalProperties=False,
            ),
        ),
    )
]


def lookup(mode):
    rows = map(json.loads, (D / "results/d20/split.jsonl").read_text().splitlines())
    v = [
        r["gen_tps"]
        for r in rows
        if r["profile"] == "code_python" and r["trial"] and r["mode"] == mode
    ]
    assert len(v) == 3
    return v


def prompt(e, msg, t=None):
    v = e.tokenizer.apply_chat_template(
        msg, tools=t, enable_thinking=False, tokenize=True, add_generation_prompt=True
    )
    return list(v)


async def generate(e, p, n, code=False):
    a = e._adapter
    if hasattr(a, "_omlx_mtp_depth_seed"):
        del a._omlx_mtp_depth_seed
    t = Trace(e)
    start = time.perf_counter()
    if code:
        r = await _run_single_test(t, p, n, len(p))
    else:
        first = None
        async for part in t.stream_generate(
            prompt=p,
            temperature=0.0,
            top_p=1.0,
            max_tokens=n,
            skip_cache_store=True,
            benchmark_trace=True,
        ):
            if first is None and part.completion_tokens:
                first = part.generated_at or time.perf_counter()
        end = time.perf_counter()
        stop = part.generated_until or end
        r = dict(
            ttft_ms=round((first - start) * 1000, 1),
            gen_tps=round((len(t.ids) - 1) / (stop - first), 1)
            if len(t.ids) > 1 and stop > first
            else None,
            e2e_latency_s=round(end - start, 4),
            prompt_tokens=len(p),
            completion_tokens=len(t.ids),
            cached_tokens=part.cached_tokens,
        )
    assert r["cached_tokens"] == 0 and t.ids and len(t.ids) == r["completion_tokens"]
    return dict(
        **r,
        ids=t.ids,
        sha=hashlib.sha256(json.dumps(p).encode()).hexdigest(),
        chunks=t.last.benchmark_prefill_chunks,
    )


async def task(e, cat, j, p, meta):
    if cat == "code":
        return [await generate(e, p, 128, True)], None
    if cat == "zh":
        r = await generate(e, p, 160)
        ans = e.tokenizer.decode(r["ids"]).replace("<|im_end|>", "").strip()
        match = re.search(r"[ABCD]", ans[:12])
        return [r], bool(match and match[0] == meta)
    msg, key = meta
    r = await generate(e, p, 96)
    text = e.tokenizer.decode(r["ids"])
    match = re.findall(
        r"<tool_call>\s*<function=read_benchmark>\s*<parameter=mode>\s*(base|paired|both)\s*</parameter>\s*</function>\s*</tool_call>",
        text,
    )
    if match != [key] or text.count("<tool_call>") != 1:
        print("invalid call", text[:180])
        return [r], False
    values = lookup(match[0])
    call = dict(
        type="function",
        id="call1",
        function=dict(name="read_benchmark", arguments={"mode": key}),
    )
    follow = msg + [
        dict(role="assistant", content="", tool_calls=[call]),
        dict(
            role="tool",
            tool_call_id="call1",
            name="read_benchmark",
            content=json.dumps(values),
        ),
    ]
    last = await generate(e, prompt(e, follow, tools), 64)
    answer = e.tokenizer.decode(last["ids"]).replace("<|im_end|>", "").strip()
    print("tool", match, values, answer)
    return [r, last], answer == str(median(values))


async def run(tag):
    enabled = tag != "off"
    cfg = SchedulerConfig(
        prefill_step_size=4096,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    ms = ModelSettings(
        mtp_enabled=enabled,
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
    )
    e = VLMBatchedEngine(
        str(D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"),
        trust_remote_code=True,
        model_settings=ms,
        scheduler_config=cfg,
    )
    await e.start()
    try:
        if enabled:
            lm = e._adapter._language_model
            lm._omlx_mtp_depth = 2
            lm._omlx_mtp_depth_fixed = False
        cm = CMMLUBenchmark()
        dataset = await cm.load_dataset()
        tests = []
        for j, key in enumerate(["base", "paired", "both"]):
            msg = [
                dict(
                    role="user",
                    content=f"请调用一次 read_benchmark，查询模式 {key} 的三次速度。拿到结果后计算中位数，只输出保留一位小数的数字。",
                )
            ]
            tests.append(("agent", j, prompt(e, msg, tools), (msg, key)))
            for n in (j, j + 3):
                i = [3564, 4543, 6617, 5663, 4278, 10972][n]
                item = dataset[i]
                msg = cm.format_prompt(item)
                msg[0]["content"] = msg[0]["content"].replace(
                    "请直接回答正确选项的字母（A、B、C或D）。",
                    "请先给出正确选项的字母（A、B、C或D），再用约100个汉字解释最后一道题。",
                )
                tests.append(("zh", n, prompt(e, msg), item["answer"]))
            path = (
                D.parent
                / "omlx/admin/bench_corpora"
                / ("code_mixed.txt" if j == 1 else "code_python.txt")
            )
            toks = e.tokenizer.encode(path.read_text()[j * 75000 : j * 75000 + 35000])[
                :4096
            ]
            assert len(toks) == 4096
            tests.append(("code", j, toks, None))
        modes = ["base", "paired"] if enabled else ["off"]
        for mode in modes:
            with mode_context(mode if enabled else "base"):
                await generate(e, ids(e, 512, "code_python", 0), 32, True)
        with (out / (tag + ".jsonl")).open("x") as f:
            for cat, j, p, meta in tests:
                for mode in modes if j % 2 == 0 else modes[::-1]:
                    with mode_context(mode if enabled else "base"):
                        rows, ok = await task(e, cat, j, p, meta)
                    for turn, r in enumerate(rows):
                        print(
                            mode,
                            cat,
                            j,
                            turn,
                            r["prompt_tokens"],
                            len(r["ids"]),
                            r["gen_tps"],
                            ok,
                        )
                        save(f, dict(**r, mode=mode, cat=cat, j=j, turn=turn, ok=ok))
    finally:
        await e.stop()


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
