"""Recompute the M1 Max crossover from JSONL requests and raw PSTR samples."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

ARMS = ("A1", "B1", "B2", "A2")
UPSTREAM = "5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diff(x, y):
    if len(x["ids"]) != len(y["ids"]):
        raise ValueError("Unequal output lengths")
    return next(
        (i for i, (u, v) in enumerate(zip(x["ids"], y["ids"]), 1) if u != v), None
    )


def integrate(samples, start, end):
    if not samples[0][0] <= start < end <= samples[-1][0]:
        raise ValueError("Missing power samples")
    total = 0.0
    for (a, w), (b, _) in zip(samples, samples[1:]):
        if not (a < b and w > 0):
            raise ValueError("Invalid SMC trace")
        total += max(0, min(end, b) - max(start, a)) * w
    return total


def energy(path, name, rows):
    data = json.loads((path / (name + "-energy.json")).read_text())
    samples = data["samples"]
    idle0, idle1 = data["idle"]
    start, end = rows[0]["t0"], rows[-1]["t1"]
    duration = end - start
    gross = integrate(samples, start, end)
    return dict(
        arm=name,
        window_s=duration,
        request_s=sum(r["e2e_latency_s"] for r in rows),
        system_j=gross,
        system_wh=gross / 3600,
        system_w=gross / duration,
        idle_w=integrate(samples, idle0, idle1) / (idle1 - idle0),
        shift1_j=integrate(samples, start + 1, end + 1),
        shift1p8_j=integrate(samples, start + 1.8, end + 1.8),
        gpu_j=sum(r["gpu_j"] for r in rows)
        if all(r["gpu_j"] > 0 for r in rows)
        else None,
        process_j=sum(r["process_j"] for r in rows),
        cpu_s=sum(r["user_s"] + r["sys_s"] for r in rows),
    )


def delta(a, b):
    return f"{(b / a - 1) * 100:+.2f}%" if a else "—"


def main(path):
    all_rows = []
    cases = {}
    active = {}
    for name in (*ARMS, "A0"):
        rows = [
            json.loads(line)
            for line in (path / (name + ".jsonl")).read_text().splitlines()
        ]
        expected = [False] * 8 if name == "A0" else [True] * 8 + [False] * 8
        if [r["warm"] for r in rows] != expected:
            raise ValueError(name)
        for r in rows:
            if (
                r["arm"] != name
                or r["cached_tokens"]
                or r["prompt_tokens"] != r["n"]
                or len(r["ids"]) != r["completion_tokens"]
                or len(r["ids"]) != (32 if r["warm"] else 128)
            ):
                raise ValueError((name, r["serial"]))
            r.update(r.pop("metrics"))
            all_rows.append(r)
        active[name] = rows[-8:]
        cases[name] = {r["sha"]: r for r in rows[-8:]}
        if len(cases[name]) != 8 or cases[name].keys() != cases["A1"].keys():
            raise ValueError("Mismatched or duplicate prompts")
        if list(cases[name]) != (
            list(cases["A1"]) if name.endswith("1") else list(reversed(cases["A1"]))
        ):
            raise ValueError("Unexpected order")
    for r in all_rows:
        r["first_diff_A0"] = None if r["warm"] else diff(r, cases["A0"][r["sha"]])
    write_csv(
        path / "M1-Max-AB.csv",
        [
            {k: v for k, v in row.items() if k not in ("ids", "hits", "chunks")}
            for row in all_rows
        ],
    )
    power = [energy(path, name, active[name]) for name in ARMS]
    write_csv(path / "M1-Max-energy.csv", power)
    groups = [
        [r for name in ARMS if name.startswith(side) for r in active[name]]
        for side in "AB"
    ]
    ref = (
        (path / "commit.txt").read_text().strip()
        if (path / "commit.txt").exists()
        else "工作树"
    )
    lines = [
        "# M1 Max 单请求累计测试 · 2026-12-13",
        "",
        f"官方 [main · {UPSTREAM[:8]}](https://github.com/jundot/omlx/commit/{UPSTREAM}) 与本地 feature/qwen4-m1-max-prefill `{ref}` 对照。A 从官方源码独立编译，B 用 local/m1max/profile32.py。B 的归档和实际启用范围见包内 local/m1max/README.md。",
        "",
        "Mac Studio · M1 Max · 10 核 CPU · 24 核 GPU · 64 GiB 统一内存 · MLX 0.32.5 · Qwen4-35B-A3B-oQ3e-mtp 95e250a45e26。两侧使用相同混合量化权重、FP16 激活、SSD PLE、8192 步长、自适应 MTP 上限 3、单并发贪心和空前缀缓存。",
        "",
        "## 延迟与速度",
        "",
        "官方 benchmark 语料和引擎计时，6 段短输入、2 段长输入。A1 → B1 → B2 → A2 各启动新进程，后两轮反序。每轮 8 次预热各生成 32 token，正式各生成 128 token。每版正式 16 请求，共 38,912 输入、2,048 输出。下表为分长度请求中位数，TTFT 含调度等开销。变化均按 B/A − 1 计算。",
        "",
        "|输入|指标|A 官方|B 累计|变化|",
        "|---:|---|---:|---:|---:|",
    ]

    def compare(title, values):
        a, b = values
        lines.append(f"|{title}|{a:,.3f}|{b:,.3f}|{delta(a, b)}|")

    for n in (512, 8192):
        for key, label in [
            ("processing_tps", "Prefill tok/s"),
            ("gen_tps", "Decode tok/s"),
            ("ttft_ms", "首 token ms"),
            ("e2e_latency_s", "端到端 s"),
        ]:
            compare(
                f"{n}|{label}",
                [median(r[key] for r in g if r["n"] == n) for g in groups],
            )
    lines.extend(
        [
            "",
            "## 完成相同数量请求的资源与能耗",
            "",
            "|两轮合计或峰值|A 官方|B 累计|变化|",
            "|---|---:|---:|---:|",
        ]
    )

    def sums(key):
        return [sum(r[key] for r in power if r["arm"][0] == side) for side in "AB"]

    for key, label in [
        ("request_s", "请求耗时合计 s"),
        ("window_s", "整轮计量窗口 s"),
        ("system_wh", "整机电量 Wh"),
        ("system_j", "整机能量 J"),
        ("process_j", "进程归因能量 J"),
        ("cpu_s", "进程 CPU 时间 s"),
    ]:
        compare(label, sums(key))
    compare(
        "整机平均功率 W", [v / t for v, t in zip(sums("system_j"), sums("window_s"))]
    )
    valid = []
    missing = []
    for i in "12":
        for sha, x in cases["A" + i].items():
            y = cases["B" + i][sha]
            if x["gpu_j"] > 0 and y["gpu_j"] > 0:
                valid.append((x, y))
            else:
                missing.extend(
                    f"{z['arm']} 第 {z['serial'] - 8} 条 {z['profile']} {z['n']} token，Metal 执行 {z['gpu_ms'] / 1000:.2f} 秒"
                    for z in (x, y)
                    if z["gpu_j"] <= 0
                )
    if valid:
        compare(
            f"GPU 能量 J（有效 {len(valid)} 对）",
            [sum(pair[j]["gpu_j"] for pair in valid) for j in (0, 1)],
        )
    compare("请求吞吐量 次/分钟", [16 * 60 / t for t in sums("request_s")])
    for key, label, reduce, scale in [
        ("gpu_ms", "Metal 命令执行覆盖时间 s", sum, 1000),
        ("footprint_peak", "进程物理内存峰值 GiB", max, 2**30),
        ("rss_peak", "进程 RSS 峰值 GiB", max, 2**30),
        ("peak_memory_bytes", "MLX 峰值 GiB", max, 2**30),
        ("disk_read", "进程磁盘读取 MiB", sum, 2**20),
        ("disk_write", "进程磁盘写入 MiB", sum, 2**20),
        ("pageins", "进程 pageins", sum, 1),
    ]:
        compare(label, [reduce(r[key] for r in g) / scale for g in groups])
    lines.extend(
        [
            "",
            "## 分轮复核",
            "",
            "|轮次|窗口 s|整机 W|空闲 W|整机 Wh|GPU J|CPU s|512 Prefill|512 Decode|8192 Prefill|8192 Decode|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in power:
        name = row["arm"]
        metrics = [
            row[k]
            for k in ("window_s", "system_w", "idle_w", "system_wh", "gpu_j", "cpu_s")
        ]
        metrics.extend(
            median(r[k] for r in active[name] if r["n"] == n)
            for n in (512, 8192)
            for k in ("processing_tps", "gen_tps")
        )
        lines.append(
            "|"
            + name
            + "|"
            + "|".join(f"{v:.3f}" if v is not None else "缺失" for v in metrics)
            + "|"
        )
    lines.extend(
        [
            "",
            "GPU 计数缺失或为零的请求与其配对项仅从 GPU 能量统计中排除。未填补缺失值。"
            + "。".join(missing),
            "",
            "整轮窗口从首条正式请求开始到末条结束，含请求间记录间隙，不含启动、预热、HTTP 和模型加载。CPU 为用户态与内核态时间之和。Metal 时间按命令缓冲区执行区间取并集。内存每 50 ms 和端点采样，可能漏掉瞬时峰值。内存指标有重叠。文件缓存跨轮保留，磁盘差异不能推断冷启动收益。",
            "",
            f"整机按 [SMC PSTR](https://github.com/sebhildebrandt/macos-smc/blob/main/docs/smc-keys.md) 约 10 Hz 读取并按前值积分，传感器约每秒更新。计入后台负载，未扣除空闲功耗，也没有插座电表校准。积分窗口整体后移 1 秒和 1.8 秒，变化为 {delta(*sums('shift1_j'))} 和 {delta(*sums('shift1p8_j'))}。GPU 是请求期间全系统 IOReport GPU Energy，进程归因由 macOS ri_energy_nj 读取，三个能量口径不能相加。",
            "",
            "## 输出一致性",
            "",
            "A0 是同一官方代码关闭 MTP 的独立贪心参考，排除在性能统计外。下表核对每次全部 128 个输出 ID，数字为首次分叉的 token 序号，从 1 起算。相同只表示该段完全相符。",
            "",
        ]
    )
    pairs = [
        ("A1", "B1"),
        ("A2", "B2"),
        ("A1", "A0"),
        ("A2", "A0"),
        ("B1", "A0"),
        ("B2", "A0"),
        ("A1", "A2"),
        ("B1", "B2"),
    ]
    lines.extend(
        [
            "|语料 / 位置或编号|输入|" + "|".join(f"{x} ↔ {y}" for x, y in pairs) + "|",
            "|---|---:|" + "---:|" * len(pairs),
        ]
    )
    counts = [0] * len(pairs)
    for sha, r in cases["A1"].items():
        diffs = [diff(cases[x][sha], cases[y][sha]) for x, y in pairs]
        counts = [a + (b is None) for a, b in zip(counts, diffs)]
        lines.append(
            f"|{r['profile']} / {r['trial']}|{r['n']}|"
            + "|".join(str(d or "相同") for d in diffs)
            + "|"
        )
    lines.extend(
        [
            "|完全一致|共 8 条|" + "|".join(str(c) for c in counts) + "|",
            "",
            "分叉后的生成内容会影响专家选择和 MTP 接受率。以上速度衡量实际生成路径，无法拆分成纯内核收益。仅两轮、8 个唯一输入，无法据此推断普遍准确率或持续负载下的节电比例。",
            "",
            "## 各输入两轮平均速度",
            "",
            "|输入 / 语料 / 编号|A Prefill|B Prefill|A Decode|B Decode|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for sha, r in cases["A1"].items():
        values = [
            median(cases[side + i][sha][k] for i in "12")
            for k in ("processing_tps", "gen_tps")
            for side in "AB"
        ]
        lines.append(
            f"|{r['n']} / {r['profile']} / {r['trial']}|"
            + "|".join(f"{v:.2f}" for v in values)
            + "|"
        )
    (path / "M1-Max-AB.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
