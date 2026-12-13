"""Reproduce the adaptive C++ Decode comparison from the saved measurements."""

import json
import sys
from pathlib import Path
from statistics import median

from results import ARMS, delta, diff, energy, write_csv


def read(path, name):
    rows = [
        json.loads(line) for line in (path / (name + ".jsonl")).read_text().splitlines()
    ]
    if [r["warm"] for r in rows] != [True] * 8 + [False] * 8:
        raise ValueError(f"{name} incomplete")
    for r in rows:
        if (
            r["arm"] != name
            or r["prompt_tokens"] != r["n"]
            or r["cached_tokens"]
            or len(r["ids"]) != r["completion_tokens"]
            or len(r["ids"]) != (32 if r["warm"] else 256)
        ):
            raise ValueError((name, r["serial"]))
        r.update(r.pop("metrics"))
        hits = r.pop("hits")
        timing = hits["cycles"]
        for key in (
            "cycles",
            "native",
            "reused",
            "segments",
            "emitted",
            "cpu_ns",
            "wall_ns",
            "copy",
            "0",
            "1",
            "2",
            "3",
            "starts",
            "fallback",
        ):
            r[key] = timing.get(key, 0)
        if name.startswith("B") and r["native"] + r["fallback"] != r["cycles"]:
            raise ValueError("Missing native counter")
        r["head_calls"] = hits["head"].get("calls", 0)
        r["decode_s"] = r["e2e_latency_s"] - r["ttft_ms"] / 1000
        r["decode_gpu_ms"] = r["gpu_ms"] - r["gpu_prefill_ms"]
    return rows


def rate(g):
    return sum(r["completion_tokens"] for r in g) / sum(r["decode_s"] for r in g)


def total(g, k):
    return sum(r[k] for r in g)


def main(path):
    runs = {n: read(path, n) for n in ARMS}
    active = {n: rows[8:] for n, rows in runs.items()}
    power = {n: energy(path, n, rows) for n, rows in active.items()}
    cases = {n: {r["sha"]: r for r in rows} for n, rows in active.items()}
    order = list(cases["A1"])
    if len(order) != 8 or any(
        list(group) != (order if n.endswith("1") else order[::-1])
        for n, group in cases.items()
    ):
        raise ValueError("Different prompts or order")
    groups = [
        [r for n, rows in active.items() if n[0] == side for r in rows] for side in "AB"
    ]
    pairs = [(x, cases["B" + x["arm"][1]][x["sha"]]) for x in groups[0]]
    for x, y in pairs:
        x["first_difference"] = y["first_difference"] = diff(x, y)
    write_csv(
        path / "Native-requests.csv",
        [
            {
                k: v
                for k, v in r.items()
                if k not in ("ids", "chunks", "first_difference")
            }
            | {"first_difference": r.get("first_difference")}
            for rows in runs.values()
            for r in rows
        ],
    )
    write_csv(path / "Native-energy.csv", list(power.values()))
    lines = [
        "# M1 Max 自适应 C++ Decode Loop 对照",
        "",
        "A 为本地累计版 f5c33e53。B 在相同配置上加入 C++20 协程和按验证行数复用的 MLX 计算图。两版都安装相同的验证计时探针。原生增量包含协程和构图复用，无法分别归因。",
        "",
        "Mac Studio M1 Max，10 核 CPU、24 核 GPU、64 GiB 统一内存。MLX 0.32.5，Qwen4-35B-A3B-oQ3e-mtp 95e250a45e26，原始混合量化，FP16 激活，SSD PLE，8192 分块，贪心自适应 MTP 深度上限 3。单并发，无前缀命中，每条请求清空深度历史。",
        "",
        "A1、B1、B2、A2 各启动新进程，第二组反转语料顺序。每轮先用相同 8 段官方语料各预热 32 个输出 token，再各生成 256 个。每版正式 16 条，共 38,912 输入、4,096 输出。排除加载、预热、HTTP 和退出。",
        "",
        "## 性能和资源",
        "",
        "|指标|A 累计版|B 原生循环|B/A − 1|",
        "|---|---:|---:|---:|",
    ]

    def compare(label, values):
        a, b = values
        lines.append(f"|{label}|{a:,.3f}|{b:,.3f}|{delta(a, b)}|")

    def meter(key):
        return [sum(r[key] for n, r in power.items() if n[0] == side) for side in "AB"]

    compare("合并 Decode tok/s", map(rate, groups))
    compare("首 token 后总耗时 s", [total(g, "decode_s") for g in groups])
    compare("请求总耗时 s", meter("request_s"))
    for n in (512, 8192):
        for key, label in (
            ("processing_tps", "Prefill tok/s"),
            ("gen_tps", "Decode tok/s"),
            ("ttft_ms", "首 token ms"),
            ("e2e_latency_s", "请求耗时 s"),
        ):
            compare(
                f"{n} 输入中位 {label}",
                [median(r[key] for r in g if r["n"] == n) for g in groups],
            )
    compare(
        "验证线程 CPU ms/周期",
        [total(g, "cpu_ns") / 1e6 / total(g, "cycles") for g in groups],
    )
    compare(
        "验证墙钟 ms/周期",
        [total(g, "wall_ns") / 1e6 / total(g, "cycles") for g in groups],
    )
    compare("进程 CPU 时间 s", meter("cpu_s"))
    for key, label, reduce, scale in (
        ("cpu_ns", "验证线程 CPU 合计 s", sum, 1e9),
        ("gpu_ms", "Metal 覆盖时间 s", sum, 1000),
        ("decode_gpu_ms", "首 token 后 Metal 覆盖 s", sum, 1000),
        ("footprint_peak", "进程物理内存峰值 GiB", max, 2**30),
        ("rss_peak", "RSS 峰值 GiB", max, 2**30),
        ("peak_memory_bytes", "MLX 峰值 GiB", max, 2**30),
        ("disk_read", "磁盘读取 MiB", sum, 2**20),
        ("disk_write", "磁盘写入 MiB", sum, 2**20),
    ):
        compare(label, [reduce(r[key] for r in g) / scale for g in groups])
    lines.extend(
        [
            "",
            "合并 Decode 沿用官方分子口径，输出 token 总数除以首 token 后总秒数，后者由逐条请求耗时减去 TTFT 得到。分长度行使用官方逐请求指标的中位数。验证周期会随接受率和动态深度变化。验证线程 CPU 只计入链式 MTP 验证函数，进程 CPU 含预填与其余线程。Metal 时间按命令缓冲区的执行区间取并集。内存按 50 ms 与端点采样，可能漏掉瞬时峰值。磁盘受页缓存影响。",
            "",
            "## 能源",
            "",
            "|指标|A 累计版|B 原生循环|B/A − 1|",
            "|---|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("window_s", "整轮计量窗口 s"),
        ("system_wh", "整机电量 Wh"),
        ("system_j", "整机能量 J"),
        ("process_j", "进程归因能量 J"),
    ):
        compare(label, meter(key))
    compare(
        "整机平均功率 W", [v / t for v, t in zip(meter("system_j"), meter("window_s"))]
    )
    valid = [p for p in pairs if all(r["gpu_j"] > 0 for r in p)]
    if valid:
        compare(
            f"GPU 能量 J（有效 {len(valid)} 对）",
            [sum(p[j]["gpu_j"] for p in valid) for j in (0, 1)],
        )
    lines.extend(
        [
            "",
            f"整机按 SMC PSTR 读数积分，含其他进程，从首个正式请求开始到最后一个结束，含请求间记录间隙。按 10 Hz 读取，传感器约每秒更新。整体窗口延后 1 秒、1.8 秒，电量变化为 {delta(*meter('shift1_j'))}、{delta(*meter('shift1p8_j'))}。未扣空闲功耗，无插座电表校准。IOReport GPU Energy 为请求窗口内全系统 GPU 能量，剔除非正值及其配对项。进程归因能量取自 ri_energy_nj，不能与 GPU 或整机相加。",
            "",
            "## 反序与覆盖情况",
            "",
            "|轮次|合并 Decode|请求秒|CPU 秒|整机 Wh|空闲 W|深度 0 / 1 / 2 / 3|复制周期|原生 / 全部链式验证|链式输出数|",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for n, g in active.items():
        e = power[n]
        depths = " / ".join(str(total(g, k)) for k in "0123")
        lines.append(
            f"|{n}|{rate(g):.2f}|{e['request_s']:.3f}|{e['cpu_s']:.2f}|{e['system_wh']:.4f}|{e['idle_w']:.2f}|{depths}|{total(g, 'copy')}|{total(g, 'native')} / {total(g, 'cycles')}|{total(g, 'emitted')}|"
        )
    b = groups[1]
    matches = sum(not diff(x, y) for x, y in pairs)
    wins = sum(y["gen_tps"] > x["gen_tps"] for x, y in pairs)
    lines.extend(
        [
            "",
            f"B 复用 {total(b, 'reused'):,} 个 GDN 层图和 {total(b, 'segments'):,} 个注意力前后片段，动态草稿预测 {total(b, 'head_calls'):,} 次。调度器可在低接受率时切回普通单 token 解码，初始化与普通解码不计入链式验证。",
            "",
            f"## 逐条配对 · {matches}/16 完全相同，{wins}/16 生成更快",
            "",
            "每行配对使用相同输入哈希，逐一比较全部 256 个输出 ID。首次分叉从 1 起算。两轮、8 个唯一输入无法证明普遍效果。",
            "",
            "|轮次|语料 / 偏移或编号|输入|A Decode|B Decode|变化|首次分叉|",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for x, y in pairs:
        lines.append(
            f"|{x['arm'][1]}|{x['profile']} / {x['trial']}|{x['n']}|{x['gen_tps']}|{y['gen_tps']}|{delta(x['gen_tps'], y['gen_tps'])}|{diff(x, y) or '相同'}|"
        )
    (path / "Native-AB.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
