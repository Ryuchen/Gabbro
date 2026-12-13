from split import *
import statistics as st

out = []
a = out.append
data = []
calls = []
for tag, gpu in [("first", None), ("cpu", "gpu"), ("lab", "labgpu"), ("fix", "fixgpu")]:
    trials = {r["serial"]: r for r in map(json.loads, (root / (tag + ".jsonl")).open())}
    assert len(trials) == dict(first=14, cpu=20, lab=24, fix=18)[tag]
    for r in trials.values():
        r["run"] = tag
        assert r["prompt_tokens"] == 1025 and not r["cached_tokens"]
        if r["trial"]:
            calls.append(r)
    groups = defaultdict(list)
    for x in join(tag, gpu) if gpu else load(tag):
        if not x["trial"]:
            continue
        r = next(
            r
            for r in trials.values()
            if all(r[k] == x[k] for k in ["variant", "profile", "trial"])
        )
        z = r["cycles"][x["cycle"] - 1]
        assert abs(x["ms"] - x["gpu"] - x["queued"] - x["empty"]) < 0.00003
        x["serial"] = r["serial"]
        x["offset_ms"] = round((z[0] - r["cycles"][0][0]) * 1e3, 3)
        x["synthetic_ms"] = (
            round(max(0, min(z[1], r["burst"][1]) - max(z[0], r["burst"][0])) * 1e3, 4)
            if r.get("burst")
            else 0
        )
        x["completion_tokens"] = r["completion_tokens"]
        x["sha256"] = r["sha"]
        x.pop("time", None)
        data.append(x)
        groups[r["serial"]].append(x)
    for r in trials.values():
        if not r["trial"]:
            continue
        r["slow"] = sum(x["ms"] > 40 for x in groups[r["serial"]])
        r["load_s"] = r["burst"][1] - r["burst"][0] if r.get("burst") else 0
        r["tail_s"] = (
            max(0, r["burst"][1] - r["cycles"][-1][1]) if r.get("burst") else 0
        )
for p, n in [("code_python", 384), ("novel_en", 384), ("code_python", 192)]:
    group = [r for r in calls if r["profile"] == p and r["completion_tokens"] == n]
    assert (
        len(
            set(
                (r["prompt_hash"], r["sha"], tuple(tuple(z[2:4]) for z in r["cycles"]))
                for r in group
            )
        )
        == 1
    )
assert len(calls) == 65 and len(data) == 10730
with (root / "cycles.csv").open("w") as f:
    fields = list(dict.fromkeys(k for x in data for k in x))
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(data)
a("""# M1 Max 单请求 Decode 第五轮研究

2026-12-12 · Apple M1 Max 24 核 GPU、64 GiB 统一内存 · Qwen4-35B-A3B-oQ3e-mtp 95e250a45e26 · MLX 0.32.5 · oMLX 0.8.6rc1，沿用上一轮工作区。

**结论**　短时 CPU 竞争足以复现连续慢周期。GPU 完成这一段工作的时间会变长，提交与等待的开销也会增加。推理线程单独提高调度优先级，压力下的中位数只从 62.5 变为 62.8 tok/s。保持 oMLX 默认调度，优先把密集的后台任务错开。

## 现场复测

直接调用 VLMBatchedEngine，单请求，固定 MTP 深度 1，FP16，PLE 映射 SSD，预填充分块 2048，输入 1025 tokens，温度 0，缓存零命中。每个条件预热一次后测量，以下保留全部正式轮次。速度为内置 gen_tps，统计首 token 之后的生成阶段。每个验证周期可能产生多个 token。沿用上轮的 40 ms 阈值标记慢周期。

前两组未添加测试负载，每次生成 384 tokens。first 记录主机和 Metal 时间，cpu 另采集进程计数器和 GPU 性能状态。相同输入和输出长度下，所有正式轮次的文本 SHA-256、逐周期草稿深度和接受数量一致。

| 组别 | 输入 | 逐轮 tok/s | 中位 tok/s | 超过 40 ms 的周期 |
|---|---|---|---:|---:|""")
for tag in ["first", "cpu"]:
    for profile, name in [("code_python", "Python"), ("novel_en", "英文")]:
        g = [r for r in calls if r["run"] == tag and r["profile"] == profile]
        a(
            f"| {tag} | {name} | {' / '.join(str(x['gen_tps']) for x in g)} | {median(x['gen_tps'] for x in g):.2f} | {sum(x['slow'] for x in g)} / {sum(len(x['cycles']) for x in g)} |"
        )
a("""
### 一次自然发生的连续掉速

cpu 组 Python 第 7 轮降至 58.3 tok/s。第 144 至 180 个周期中，31 个超过 40 ms。对照取其余 8 轮中相同序号的中位数，再对这 31 个位置求平均。由于按慢周期筛选，这张表只用来解释该次掉速。

| 每个验证周期 | 同位置对照 | 慢周期 |
|---|---:|---:|""")
g = [x for x in data if x["run"] == "cpu" and x["profile"] == "code_python"]
slow = [x for x in g if x["trial"] == 7 and x["ms"] > 40]
for k, title in zip(
    "ms gpu queued empty cpu inst big p6".split(),
    [
        "总时长 ms",
        "Metal 执行区间 ms",
        "已提交且尚未执行，有排队工作 ms",
        "暂无已提交的 Metal 工作 ms",
        "推理线程 CPU 用时 ms",
        "进程指令数，百万条",
        "进程 CPU 时间中性能核占比 %",
        "GPU 在 P6 的时间占比 %",
    ],
):
    ctrl = [
        median(x[k] for x in g if x["cycle"] == z["cycle"] and x["trial"] != 7)
        for z in slow
    ]
    a(f"| {title} | {mean(ctrl):.2f} | {mean(z[k] for z in slow):.2f} |")
assert all(not x[k] for x in slow for k in ["major", "bytes_read", "page_wait", "gc"])
a("""
额外的约 27.4 ms 中，约 10.0 ms 落在 Metal 执行区间，另约 17.4 ms 在执行区间之外。推理 CPU 时间可能与 GPU 重叠，不能再次相加。这 31 个周期没有记录到主缺页、磁盘读取、分页等待或 Python GC 启动。没有证据支持通过改 PLE 常驻策略解决这次问题。

同一时间窗内，系统进程计数器采到 Orca Agents 约 6.4 核的短时峰值。后续 lab 组无合成负载的两次低值也出现了连续慢周期，同名进程的独立采样未出现相当峰值。多个进程均可能造成竞争，不能归因于特定应用。上一轮 160–184 ms 的极端峰值也没有同一套计数器，不能追溯认定原因。

## 受控复现

下面两组均为 192 tokens 的相同 Python 续写。测试条件按轮次交替正反顺序，单进程、单模型，每组各五次。辅助进程从第 25 个验证周期开始执行纯整数运算，不使用 GPU。没有改变其他进程的配置。无合成负载的轮次仍受日常系统活动影响。

### 固定 1 秒的 8 线程 CPU 负载

只在实验进程内把推理线程的 QoS 从 Default 改为 User Initiated。第 3 轮默认优先级负载组末尾另有约 0.64 秒单线程校准，与合成负载本身没有重叠。全部数据保留。

| 条件 | 逐轮 tok/s | 中位 tok/s | 慢周期 / 545 |
|---|---|---:|---:|""")


def subset(tag, key):
    return [r for r in calls if r["run"] == tag and r["variant"] == "new-1@" + key]


def med(g):
    return median(x["gen_tps"] for x in g)


def line(n, g):
    return f"| {n} | {' / '.join(str(x['gen_tps']) for x in g)} | {med(g):.1f} | {sum(x['slow'] for x in g)} |"


for key, n in [
    ("idle", "默认"),
    ("raisedidle", "提高推理优先级"),
    ("busy", "默认 + 负载"),
    ("raised", "提高推理优先级 + 负载"),
]:
    a(line(n, subset("lab", key)))
a("""
### 固定相同的后台计算总量

推理线程一律使用默认优先级。辅助进程完成相同的 5,242,880,000 次整数递推，改变其并行度或 QoS。每次等待辅助进程完成后才开始下一轮。最后一列统计辅助任务晚于末次验证周期结束的轮数。推理提速可能以后台任务耗时增加为代价。

| 辅助任务 | 逐轮 tok/s | 中位 tok/s | 慢周期 / 545 | 任务中位耗时 s | 晚结束 |
|---|---|---:|---:|---:|---:|""")
for key, n in [
    ("eight", "8 线程 User Initiated"),
    ("four", "4 线程 User Initiated"),
    ("low", "8 线程 Background"),
]:
    g = subset("fix", key)
    a(
        line(n, g)
        + f" {median(r['load_s'] for r in g):.2f} | {sum(r['tail_s'] > 0 for r in g)} / 5 |"
    )
    print(
        n,
        med(g),
        [x["gen_tps"] for x in g],
        sum(r["slow"] for r in g),
        median(r["load_s"] for r in g),
        sum(r["tail_s"] > 0 for r in g),
    )
a("""
在这组 CPU 任务中，4 线程和 8 线程低优先级分别比 8 线程 User Initiated 任务提高 9.4% 和 9.5% 的生成速度。4 线程组五次中有四次更快，所有后台计算都在验证结束前完成。低优先级组五次均更快，但后台计算五次均延续到验证结束以后。若自己能够控制后台计算，优先限制并行度或错开时间。这两组收益取决于竞争负载，无法外推到空闲机器。

## 计时边界与复核

- 65 条正式请求，10,730 个验证周期。探针只拦截独立测试进程的 Metal 命令提交，不强制同步。按验证起止时间切分每条命令，合并重叠的执行区间。没有命令执行时，按是否已有命令提交区分排队和空档。提交时间取调用 commit 的入口。执行区间可能含抢占，空档可能含其他 GPU 工作或主机等待，无法视为某一个内核的纯运行时间。
- GPU P6 是本次设备观测到的最高活跃性能档。取覆盖周期中点的约 100 ms 系统采样，精度低于单个验证周期。CPU 性能核时间用进程计数器相减得到，覆盖推理进程所有线程。计时工具有额外开销，各组只做组内比较。没有修改项目生产代码、模型或全局服务。
- CSV 每行一个正式验证周期。run、profile、variant、trial、cycle 标识条件和位置。ms 等于 gpu、queued 和 empty 之和，单位 ms。cpu 是推理线程 CPU 用时，proc 是进程 CPU 用时，inst 和 clocks 按百万计，big 和 p6 是百分比。offset_ms 为相对首周期的偏移。synthetic_ms 记录和辅助负载重叠的时间。未采样字段留空。tps 和 sha256 为整次请求的数据，不能按周期重复加权。
- 项目内的复现实验脚本在 `.dev/d6/`，原始数据在 `.dev/results/d6/`。用 `.dev/run python .dev/d6/report.py` 和 `.dev/run python .dev/d6/plot.py` 离线复核。正式 A/B 建议保留完整轮次与慢周期分布，同时记录外部负载。""")
(root / "report.md").write_text("\n".join(out) + "\n")
