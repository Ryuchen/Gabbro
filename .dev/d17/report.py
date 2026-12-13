"""Pair raw oMLX results and fail on mismatched prompts or invalid runs."""

import asyncio
import csv
import hashlib
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parents[1]
OUT = D / "results/d17"
sys.path.insert(0, str(D.parent))
NAME = "M1-Max-oMLX-Official-AB"
BASE, OPT, EXTRA = sys.argv[1:] or ("stock", "current", "stockextra")
SIZES = {"cmmlu": 80, "mmlu": 70, "arc_challenge": 50}
SETS = {
    "cmmlu": "CMMLU",
    "mmlu": "MMLU",
    "arc_challenge": "ARC-Challenge",
    "long": "MMLU 长题加测",
}
SCENES = {
    ("code_python", 1024): "Python 1,024",
    ("code_python", 4096): "Python 4,096",
    ("novel_en", 4096): "英文小说 4,096",
}


def load(tag, kind):
    return [
        json.loads(v) for v in (OUT / f"{tag}-{kind}.jsonl").read_text().splitlines()
    ]


def export(kind, rows):
    with (OUT / f"{NAME}-{kind}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


async def sources():
    from omlx.eval.arc import ARCChallengeBenchmark
    from omlx.eval.cmmlu import CMMLUBenchmark
    from omlx.eval.mmlu import MMLUBenchmark

    lookup = {}
    for cls in (CMMLUBenchmark, MMLUBenchmark, ARCChallengeBenchmark):
        bench = cls()
        for i, item in enumerate(await bench.load_dataset(), 1):
            lookup.setdefault((bench.name, digest(item)), (i, item, bench))
    return lookup


def checkqa(lookup):
    rows = []
    for kind, tag in (("qa", BASE), ("long", EXTRA)):
        left, right = load(tag, kind), load(OPT, kind)
        assert Counter(i["dataset"] for i in left) == (
            SIZES if kind == "qa" else {"mmlu": 10}
        )
        for a, b in zip(left, right, strict=True):
            for col in (
                "dataset",
                "index",
                "subject",
                "expected",
                "n",
                "prompt",
                "item",
            ):
                assert a[col] == b[col], (col, a, b)
            for x in (a, b):
                assert x["cached"] == 0 and 0 < x["tok"] <= 128
                assert x["finish"] in ("stop", "length")
                assert (x["predicted"] == x["expected"]) == x["correct"]
            line, item, bench = lookup[a["dataset"], a["item"]]
            assert digest(bench.format_prompt(item)) == a["prompt"]
            assert item["answer"] == a["expected"]
            key = a["dataset"] if kind == "qa" else "long"
            same = a["predicted"] == b["predicted"]
            status = (
                "同对"
                if a["correct"] and b["correct"]
                else "对转错"
                if a["correct"]
                else "错转对"
                if b["correct"]
                else "同错"
                if same
                else "异答均错"
            )
            rows.append(
                dict(
                    group=key,
                    number=a["index"] + 1,
                    source_row=line,
                    subject=a["subject"] or "",
                    prompt_tokens=a["n"],
                    expected=a["expected"],
                    baseline=a["predicted"],
                    optimized=b["predicted"],
                    result=status,
                    same_answer=same,
                    same_response=a["sha"] == b["sha"],
                    base_ok=a["correct"],
                    opt_ok=b["correct"],
                    base_tokens=a["tok"],
                    opt_tokens=b["tok"],
                    base_finish=a["finish"],
                    opt_finish=b["finish"],
                    base_s=round(a["elapsed"], 5),
                    opt_s=round(b["elapsed"], 5),
                    native_starts=b["starts"],
                    hybrid_ops=b["ops"],
                    prompt_sha256=a["prompt"],
                    item_sha256=a["item"],
                )
            )
    assert len({i["item_sha256"] for i in rows}) == 210
    assert all(r["hybrid_ops"] > 0 for r in rows if r["group"] == "long")
    return rows


METRICS = {
    "processing_tps": "Prefill · tok/s",
    "ttft_ms": "首 token · ms",
    "gen_tps": "Decode · tok/s",
    "tpot_ms": "每 token · ms",
    "e2e_latency_s": "总耗时 · s",
}


def checkspeed():
    rows = []
    for a, b in zip(load(BASE, "speed"), load(OPT, "speed"), strict=True):
        for col in (
            "profile",
            "n",
            "trial",
            "prompt",
            "prompt_tokens",
            "completion_tokens",
            "chunks",
        ):
            assert a[col] == b[col], (col, a, b)
        assert (
            a["cached_tokens"] == b["cached_tokens"] == 0
            and a["n"] == a["prompt_tokens"]
        )
        assert a["ops"] == 0 and b["starts"] == 1 and b["plans"] > 0
        assert b["ops"] == 30 * sum(n // 2048 for n in b["chunks"])
        if b["ops"]:
            assert min(b[k] for k in ("cpu_ms", "gpu_ms", "ane_ms")) > 0
        if a["trial"]:
            assert a["chunks"] == [a["n"] - 1] and b["ops"] == (
                30 if b["n"] == 4096 else 0
            )
        if not a["trial"]:
            continue
        assert a["completion_tokens"] == 128
        row = dict(
            profile=a["profile"],
            n=a["n"],
            trial=a["trial"],
            same_text=a["sha"] == b["sha"],
            opt_gdn_ops=int(b["ops"]),
            opt_cpu_ms=b["cpu_ms"],
            opt_gpu_ms=b["gpu_ms"],
            opt_ane_ms=b["ane_ms"],
            prompt_sha256=a["prompt"],
        )
        for k in (*METRICS, "peak_memory_bytes"):
            row["base_" + k] = a[k]
            row["opt_" + k] = b[k]
            row["delta_pct_" + k] = round(100 * (b[k] / a[k] - 1), 3)
        rows.append(row)
    assert Counter((i["profile"], i["n"], i["trial"]) for i in rows) == Counter(
        (p, n, t) for p, n in SCENES for t in (1, 2, 3)
    )
    return rows


def metrics(speed):
    for (profile, n), label in SCENES.items():
        subset = [s for s in speed if s["profile"] == profile and s["n"] == n]
        for k, title in METRICS.items():
            a, b = (
                [r[version + "_" + k] for r in subset] for version in ("base", "opt")
            )
            m1, m2 = median(a), median(b)
            change = 100 * (m2 / m1 - 1)
            wins = sum(
                y > x if k.endswith("tps") else y < x for x, y in zip(a, b, strict=True)
            )
            yield label, title, m1, m2, change, wins, a, b


def score(rows):
    n = len(rows)
    a, b = [sum(r[k] for r in rows) for k in ("base_ok", "opt_ok")]
    return [
        n,
        f"{a} / {n} · {a / n:.1%}",
        f"{b} / {n} · {b / n:.1%}",
        f"{100 * (b - a) / n:+.1f}",
        sum(r["same_answer"] for r in rows),
        sum(r["same_response"] for r in rows),
    ]


def summarize(qa, speed):
    regular = qa[:200]
    print("QA", score(regular), Counter(r["result"] for r in regular))
    for k in SETS:
        group = [i for i in qa if i["group"] == k]
        print(
            k,
            score(group),
            Counter(r["result"] for r in group),
            min(r["prompt_tokens"] for r in group),
            max(r["prompt_tokens"] for r in group),
        )
    for key in ("base", "opt"):
        print(
            key,
            "seconds",
            sum(r[key + "_s"] for r in regular),
            "tokens",
            sum(r[key + "_tokens"] for r in regular),
            "length",
            sum(r[key + "_finish"] == "length" for r in regular),
        )
    print(
        "GDN",
        sum(r["hybrid_ops"] > 0 for r in regular),
        "native",
        sum(r["native_starts"] > 0 for r in regular),
    )
    print("same continuation", sum(s["same_text"] for s in speed))
    for label, title, a, b, delta, wins, x, y in metrics(speed):
        print(label, title, a, b, round(delta, 2), wins, x, y)


def table(head, rows, ident=""):
    text = (
        f'<table id="{ident}"><thead><tr>'
        + "".join(f"<th>{escape(v)}</th>" for v in head)
        + "</tr></thead><tbody>"
    )
    for att, values in rows:
        text += f"<tr {att}>"
        for v in values:
            style, v = v if isinstance(v, tuple) else ("", v)
            text += f'<td class="{style}">{escape(str(v))}</td>'
        text += "</tr>"
    return text + "</tbody></table>"


def recheck():
    a, b = [
        [r for r in load(tag, "qa") if r["index"] % (SIZES[r["dataset"]] // 10) == 0]
        for tag in (BASE, OPT)
    ]
    c = load(EXTRA, "repeat")
    assert len(c) == 30
    for i, j in zip(a, c, strict=True):
        assert all(i[k] == j[k] for k in ("dataset", "n", "item", "prompt", "expected"))
        assert j["cached"] == 0 and j["finish"] in ("stop", "length")
    matches = sum(i["sha"] == j["sha"] for i, j in zip(a, c, strict=True))
    t0, t1, t2 = [sum(i["elapsed"] for i in v) for v in (a, b, c)]
    print("repeat", t0, t1, t2, "same text", matches, "delta", 100 * (t1 / t2 - 1))
    return f"顺序复核 · 从每套主样本第一题开始等间隔抽取 10 道，共 30 道。首次基线 {t0:.2f} 秒，优化版 {t1:.2f} 秒，最后再跑基线 {t2:.2f} 秒。两次基线有 {matches} 道原始回复相同。复测不计入总分。"


def render(qa, speed):
    regular = qa[:200]
    extra = qa[200:]
    stats = score(regular)
    matched = sum(r["same_text"] for r in speed)
    cards = [
        ("基线准确率", stats[1]),
        ("优化版准确率", stats[2]),
        ("评分器提取结果一致", f"{stats[4]} / {len(regular)}"),
    ]
    fields = {
        "cards": "".join(
            f"<div><span>{label}</span><b>{v}</b></div>" for label, v in cards
        )
    }
    sc = [
        ("", [SETS[k], *score([i for i in regular if i["group"] == k])[1:]])
        for k in SIZES
    ]
    sc.append(('class="sum"', ["主样本合计", *stats[1:]]))
    sc.append(("", [SETS["long"], *score(extra)[1:]]))
    fields["accuracy"] = table(
        ["题库", "基线", "优化版", "差值（百分点）", "相同选项", "相同文本"], sc
    )
    counts = Counter(r["result"] for r in regular)
    fields["explain"] = (
        f"主样本中，基线答对而优化版答错 {counts['对转错']} 题，反向 {counts['错转对']} 题，两边都答错但选项不同 {counts['异答均错']} 题。另测的 10 道长题输入在 {min(r['prompt_tokens'] for r in extra):,} 至 {max(r['prompt_tokens'] for r in extra):,} token 之间，均触发了三端协同。"
    )
    for row in extra:
        if not row["same_answer"]:
            base = row["baseline"] or "未提取出选项"
            opt = row["optimized"] or "未提取出选项"
            trunc = "，优化版触及生成上限" if row["opt_finish"] == "length" else ""
            fields["explain"] += (
                f" 加测第{row['number']}题（源序号 {row['source_row']}）标准答案为 {row['expected']}，基线为 {base}，优化版为 {opt}{trunc}。"
            )
    sp = []
    for label, title, a, b, delta, wins, _x, _y in metrics(speed):
        if title.startswith("每"):
            continue
        style = (
            "win"
            if (title.endswith("tok/s") and delta > 0)
            or (not title.endswith("tok/s") and delta < 0)
            else "loss"
        )
        if abs(delta) < 0.05:
            style = ""
        sp.append(("", [label, title, a, b, (style, f"{delta:+.1f}%"), f"{wins} / 3"]))
    fields["speed"] = table(
        ["场景 · 输入 token", "指标", "基线", "优化版", "变化", "优化版更快"], sp
    )
    fields["speedsum"] = (
        f"9 对定长续写中，{matched} 对输出文本一致。4,096 token 的 6 对中有 {sum(i['same_text'] for i in speed if i['n'] == 4096)} 对一致。自由续写没有标准答案，输出差异也可能改变 MTP 的接受率。主样本有 {sum(i['native_starts'] > 0 for i in regular)} 题进入 C++ 验证循环，{sum(i['hybrid_ops'] > 0 for i in regular)} 题触发三端预填充。"
    )
    short, code, novel = [
        (a, b) for _, title, a, b, *_ in metrics(speed) if title.startswith("首")
    ]
    tg = [(a, b) for _, title, a, b, *_ in metrics(speed) if title.startswith("Decode")]
    fields["insight"] = (
        f"4,096 token 输入时，Python 代码与英文小说的首 token 等待时间分别变化 {(code[1] - code[0]) / 1000:+.2f} 秒和 {(novel[1] - novel[0]) / 1000:+.2f} 秒。"
        f"1,024 token 代码输入的等待时间变化 {short[1] - short[0]:+.0f} 毫秒，生成速度变化 {100 * (tg[0][1] / tg[0][0] - 1):+.1f}%。"
    )
    fields["coverage"] = (
        "1,024 token 没有触发三端协同。4,096 token 实际预填充 4,095 个 token，其中 2,048 个由三端协同投影，其余由 GPU 处理。6 次优化版长输入测速均记录到 CPU、GPU、ANE 三端耗时，每次 30 层。"
    )
    trials = []
    for r in sorted(speed, key=lambda r: (r["profile"], r["n"], r["trial"])):
        trials.append(
            (
                "",
                [
                    SCENES[r["profile"], r["n"]],
                    r["trial"],
                    r["base_processing_tps"],
                    r["opt_processing_tps"],
                    r["base_gen_tps"],
                    r["opt_gen_tps"],
                    r["base_ttft_ms"],
                    r["opt_ttft_ms"],
                    "是" if r["same_text"] else "否",
                ],
            )
        )
    fields["trials"] = table(
        [
            "场景",
            "轮",
            "基线 PP",
            "优化 PP",
            "基线 TG",
            "优化 TG",
            "基线首 token ms",
            "优化首 token ms",
            "文本相同",
        ],
        trials,
    )
    times = []
    for g, rows in [
        *((SETS[k], [i for i in regular if i["group"] == k]) for k in SIZES),
        ("主样本合计", regular),
        ("长题加测", extra),
    ]:
        for v, label, ans in [
            ("base", "基线", "baseline"),
            ("opt", "优化版", "optimized"),
        ]:
            times.append(
                (
                    'class="sum"' if g == "主样本合计" else "",
                    [
                        g,
                        label,
                        f"{sum(i[v + '_s'] for i in rows):.2f}",
                        sum(i[v + "_tokens"] for i in rows),
                        sum(i[v + "_finish"] == "length" for i in rows),
                        sum(not i[ans] for i in rows),
                    ],
                )
            )
    fields["time"] = table(
        ["题库", "版本", "用时（秒）", "输出 token", "触及上限", "未提取选项"], times
    )
    fields["options"] = "".join(
        f'<option value="{k}">{v}</option>' for k, v in SETS.items()
    )
    items = []
    for r in qa:
        flags = {
            "changed": not r["same_answer"],
            "lost": r["result"] == "对转错",
            "gained": r["result"] == "错转对",
            "cut": "length" in (r["base_finish"], r["opt_finish"]),
            "hybrid": r["hybrid_ops"] > 0,
            "diff": not r["same_response"],
        }
        flag = " ".join(k for k, v in flags.items() if v)
        aa = (r["baseline"] or "—") + ("*" if r["base_finish"] == "length" else "")
        bb = (r["optimized"] or "—") + ("*" if r["opt_finish"] == "length" else "")
        style = "win" if flags["gained"] else "loss" if flags["lost"] else ""
        items.append(
            (
                f'data-group="{r["group"]}" data-flags="{flag}"',
                [
                    SETS[r["group"]],
                    r["number"],
                    r["source_row"],
                    r["subject"] or "科学",
                    r["prompt_tokens"],
                    r["expected"],
                    aa,
                    bb,
                    (style, r["result"]),
                    "同" if r["same_response"] else "异",
                ],
            )
        )
    fields["questions"] = table(
        [
            "题库",
            "题号",
            "源序号",
            "学科",
            "输入",
            "标准",
            "基线",
            "优化",
            "判分",
            "文本",
        ],
        items,
        "items",
    )
    fields["repeat"] = recheck()
    template = Path(__file__).with_name("template.html").read_text()
    for k, v in fields.items():
        template = template.replace("@@" + k + "@@", v)
    assert "@@" not in template
    (OUT / f"{NAME}.html").write_text(template, encoding="utf-8")


if __name__ == "__main__":
    qa = checkqa(asyncio.run(sources()))
    speed = checkspeed()
    summarize(qa, speed)
    render(qa, speed)
    export("qa", qa)
    export("speed", speed)
