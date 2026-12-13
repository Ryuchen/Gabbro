import hashlib
import json
import time


def tasks():
    data = [{"id": i, "v": v} for i, v in enumerate([4, 8, -2, 7, 5, 0, 9, 1, 6, 3])]
    yield (
        "extract",
        "筛选 v 大于等于 4 的记录，保持原始顺序。只返回紧凑 JSON 对象数组，保留所有字段，不要代码块或解释。输入为 "
        + json.dumps(data),
        [d for d in data if d["v"] >= 4],
    )
    yield (
        "squares",
        "只返回 JSON 整数数组，按升序列出 1 至 32（含）每个整数的平方。不加 Markdown 或解释。",
        [i * i for i in range(1, 33)],
    )
    cities = [
        "北京",
        "南京",
        "成都",
        "杭州",
        "苏州",
        "上海",
        "武汉",
        "深圳",
        "西安",
        "广州",
        "青岛",
        "合肥",
        "厦门",
        "天津",
    ]
    yield (
        "chinese",
        "将下面的城市名列表按出现顺序去重，输出仅包含字符串的 JSON 数组，不加解释。"
        + "，".join(cities[:6] + cities[2:9] + cities[4:]),
        cities,
    )
    yield (
        "python",
        "What JSON array does this Python expression produce? Return only the compact JSON array. No explanation or code fences.\n[[n, n % 3] for n in range(12)]",
        [[n, n % 3] for n in range(12)],
    )


async def check(e, v, trial, out):
    for name, prompt, answer in tasks():
        prompt = e._apply_chat_template(
            [{"role": "user", "content": prompt}],
            chat_template_kwargs={"enable_thinking": False},
        )
        t = time.perf_counter()
        first = None
        async for part in e.stream_generate(
            prompt=prompt,
            max_tokens=160,
            temperature=0,
            top_p=1.0,
            skip_cache_store=True,
            benchmark_trace=True,
        ):
            if first is None and part.completion_tokens:
                first = time.perf_counter()
        end = time.perf_counter()
        text = part.text.strip()
        try:
            ok = json.loads(text) == answer
        except ValueError:
            ok = False
        rec = dict(
            name=name,
            v=v,
            trial=trial,
            ok=ok,
            text=text,
            n=part.completion_tokens,
            ttft=first - t,
            seconds=end - t,
            tg=(part.completion_tokens - 1) / (end - first),
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
            cache=part.cached_tokens,
        )
        with out.open("a") as f:
            print(json.dumps(rec, ensure_ascii=False), file=f)
        print(
            name,
            v,
            trial,
            ok,
            rec["n"],
            round(rec["tg"], 2),
            repr(text[:42]),
            flush=True,
        )
