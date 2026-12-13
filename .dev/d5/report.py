from summary import *
import re

main = groups("main")
final = groups("final")
pre = groups("engine")
modes = ["1", "2", "auto"]
cases = {"code_python": "Python", "novel_en": "英文"}
lines = []
add = lines.append
add("""# M1 Max 上的 3-bit MoE 解码优化

2026-12-12 · Apple M1 Max，24 核 GPU、64 GiB 统一内存。Qwen4-35B-A3B-oQ3e-mtp 版本 95e250a45e26，oMLX 0.8.6rc1，MLX 0.32.5。

**结论**　3-bit 专家内核回放耗时降低 4.4% 至 6.8%。固定 MTP 深度 1、生成 384 token 时，Python 与英文的单请求速度中位数分别提高 2.2% 和 0.8%。每组只有四对样本，自动模式下结果有升有降，暂不调整默认深度。

## 真实输入回放

从两份内置续写样本各取八个验证周期，分别使用 2、3、4 行窗口，保存 40 个 MoE 层的输入、专家编号、分数和 Gate/Up 输出。每个宽度共 640 个层调用。在同一模型进程内，用相同权重和输入运行新旧 Metal 内核，每组十轮，打乱每轮执行顺序。每轮批量执行 640 次并等待 MLX 完成，再除以调用次数。这里是主机计时的平均每层耗时，含提交开销。表中取十轮中位数。

| 窗口行数 | 内核 | 旧版 µs | 新版 µs | 耗时下降 | 更快轮数 |
|---:|---|---:|---:|---:|---:|""")
for m, k, a, b, g, w in bench("verify"):
    add(
        f"| {m} | {'Gate/Up' if k == 'gate' else 'Down'} | {a:.2f} | {b:.2f} | {g:.1%} | {w}/10 |"
    )
logs = root / "logs"
ms = re.findall(
    "^match (\\d+) (gate|down) (\\d+) of (\\d+)",
    (logs / "d5final.log").read_text(),
    re.M,
)
assert len(ms) == 6 and all(int(v[2]) == 0 for v in ms)
add(f"""
另用 CPU 对 20 个掩码项分别穷举全部 65,536 种 16 位取值，检查掩码、输入位置和缩放系数。1,310,720 次比较相同。该项只检查逐项系数。

GPU 回放总计核对 {sum(int(v[-1]) for v in ms):,} 个 FP16 输出值，逐位差异为零。Gate/Up 对照优化前采样时保存的输出。Down 使用相同的 Gate/Up 结果、路由和分数，对照原 Down 内核。

## 单请求生成

直接调用 VLMBatchedEngine。FP16 激活，PLE 映射 SSD，预填充分块 2048，输入 1025 tokens，输出 128 tokens，温度 0，前缀缓存零命中。速度为内置 gen_tps 中位数，单位 tok/s。工作区上一版和新版在同一模型进程中交替正反顺序，先各预热一次，再各测四次。对照只还原本轮的两个验证内核。每组均检查 40 层的实际内核选择。

本地 main（5872dbca）使用单独导出的源码，重新编译 attention 扩展，在同机同设置下每组测三次。main 与工作区间还包含以往的优化，表中本轮变化只比较工作区的新旧内核。自动 MTP 依据计时选择深度，生成文本有时不同。因而固定深度的同文本比较更能说明内核本身的影响。

| 输入 | MTP | main | 上一版 | 新版 | 本轮变化 | 新版更快 | 输出相同 |
|---|---|---:|---:|---:|---:|---:|---:|""")
old = []
new = []
raw = []
for p, desc in cases.items():
    for mode in modes:
        prev = main[p, "main-" + mode]
        a = final[p, "base-" + mode]
        b = final[p, "new-" + mode]
        assert len(prev) == 3 and len(a) == len(b) == 4
        assert len({q["prompt_hash"] for q in prev + a + b}) == 1
        assert [r["trial"] for r in a] == [r["trial"] for r in b]
        if mode != "auto":
            assert same(a, b) == 4
            old.extend(a)
            new.extend(b)
        label = "自动" if mode == "auto" else mode
        add(
            f"| {desc} | {label} | {med(prev):.2f} | {med(a):.2f} | {med(b):.2f} | {med(b) / med(a) - 1:+.1%} | {wins(b, a)}/4 | {same(a, b)}/4 |"
        )
        for title, rr in [("上一版", a), ("新版", b)]:
            raw.append(
                f"| {desc} | {label} | {title} | {' / '.join(str(r['gen_tps']) for r in rr)} | {med(rr, 'tpot_ms'):.2f} | {med(rr, 'ttft_ms'):.1f} |"
            )
add(f"""
固定深度的 16 对中有 {wins(new, old)} 对更快，{same(new, old)} 对文本相同。所有正式轮次均保留。上一版在深度 1 时有 36.6、38.0 tok/s 两次低值，新版自动模式也出现了 36.8 tok/s 的低值，原因未能确定。将所有固定深度的总 token 数除以总耗时，会得到 {agg(old):.2f} → {agg(new):.2f} tok/s，受上述低值影响很大，不宜将这一差距视作预期收益。内置基准的 gen_tps 以 128 为分子，tpot_ms 按首 token 之后的 127 个 token 计算。

| 输入 | MTP | 版本 | 四轮生成速度 tok/s | 后续每 token 中位耗时 ms | 首 token 中位耗时 ms |
|---|---|---|---|---:|---:|""")
add("\n".join(raw))
add("""
## 内核做了什么

3-bit 权重的每 16 个值占 6 字节。内核从偶数偏移按 3 个 16 位整数读取。每个掩码只保留至多 3 个相邻有效位，最高掩码值为 57344，可以用 FP16 精确表示。权重在高字节时按 2 的幂补偿输入缩放，仍用 FP32 累加。保留跨字节分量的原先先后顺序，避免把两次浮点累加合并成一次。模型权重仍用原布局，无需转换或常驻副本。

改动范围为 M1 Max 上已经启用融合共享专家的 FP16 验证窗口，256 选 8，隐藏维度 2048，专家中间维度 512，Gate/Up 与 Down 均为同格式 3-bit、分组 64。单行路径、其他布局、采样、缓存和自动深度选择不变。按张量布局匹配，具有相同布局的模型也可能命中。

在候选筛选中，完全展开循环使 2 行 Gate/Up 从 101.56 增至 115.07 µs。预先重排权重没有稳定超过直接按 16 位读取的候选。最初的完整模型试验中，固定深度 1 的 Python 续写测六次，对照为 67.60 tok/s，单独优化 Gate/Up 为 69.05，同时优化 Gate/Up 与 Down 为 69.10。此组不计入上面的正式复测。
""")
long = groups("confirm")
add("""## 较长输出复测

固定深度 1，单次输出改为 384 tokens。每个条件预热一次，交替四轮。各轮保留完整耗时，包括所有低值。额外计时从每轮 MTP 验证函数入口到返回，包含等待和主机工作。先取每条请求的验证周期中位数，再对四次请求取中位数。

| 输入 | 上一版 tok/s | 新版 tok/s | 变化 | 周期中位数 ms | 新版更快 | 输出相同 |
|---|---:|---:|---:|---:|---:|---:|""")
for p, desc in cases.items():
    a = long[p, "base-1"]
    b = long[p, "new-1"]
    assert len(a) == len(b) == 4 and len({r["prompt_hash"] for r in a + b}) == 1

    def cycle(rows):
        return median(median(q[0] for q in r["cycles"]) for r in rows)

    add(
        f"| {desc} | {med(a):.2f} | {med(b):.2f} | {med(b) / med(a) - 1:+.1%} | {cycle(a):.2f} → {cycle(b):.2f} | {wins(b, a)}/4 | {same(a, b)}/4 |"
    )
for p, desc in cases.items():
    for key, label in [("base-1", "上一版"), ("new-1", "新版")]:
        rr = long[p, key]
        add(
            f"\n{desc}，{label}四轮速度为 {' / '.join(str(r['gen_tps']) for r in rr)} tok/s，合并耗时折算约 {agg(rr):.2f} tok/s。"
        )
add("""
对照每个周期中草稿长度与接受数量，检查是否执行了相同的验证工作。下表保留首尾周期，单个最长周期可能包含操作系统调度或 GPU 等待。
""")
add(
    "| 输入 | 每次请求的验证周期数 | 周期序列完全一致 | 上一版最长周期 ms | 新版最长周期 ms |"
)
add("|---|---:|---:|---:|---:|")
for p, desc in cases.items():
    a = long[p, "base-1"]
    b = long[p, "new-1"]
    seqs = [tuple(tuple(z[1:]) for z in r["cycles"]) for r in a + b]
    peak = lambda rs: max(z[0] for r in rs for z in r["cycles"])
    add(
        f"| {desc} | {', '.join(map(str, sorted(set(map(len, seqs)))))} | {'是' if len(set(seqs)) == 1 else '否'} | {peak(a):.2f} | {peak(b):.2f} |"
    )
add("""
### 两次低速请求慢在哪里

按相同输入和轮次对齐新旧版本，以首 token 之后的耗时差为分母，用相同编号区间内的验证耗时差计算占比。为定位异常，事后选取各自超过 40 ms 的首个到末个周期，编号从 1 开始。没有据此删除样本。

| 较慢请求 | 超过 40 ms 的周期数 | 集中区间 | 区间多耗时 | 整段生成多耗时 | 占比 |
|---|---:|---|---:|---:|---:|""")
for profile, title, index, rev in [
    ("code_python", "Python 上一版第 1 轮", 0, False),
    ("novel_en", "英文新版第 4 轮", 3, True),
]:
    x, y = [long[profile, k][index] for k in ("base-1", "new-1")]
    if rev:
        x, y = y, x
    assert x["trial"] == y["trial"] == index + 1
    slow = [i for i, z in enumerate(x["cycles"]) if z[0] > 40]
    lo, hi = slow[0], slow[-1]
    delta = sum(x["cycles"][i][0] - y["cycles"][i][0] for i in range(lo, hi + 1))
    elapsed = (
        (x["e2e_latency_s"] - y["e2e_latency_s"]) * 1000 - x["ttft_ms"] + y["ttft_ms"]
    )
    add(
        f"| {title} | {len(slow)} | {lo + 1}–{hi + 1} | {delta:.0f} ms | {elapsed:.0f} ms | {delta / elapsed:.1%} |"
    )
add("""
两种实现都出现了连续多个验证周期变慢的现象，且同一输入的接受序列一致。下一步优先在慢周期中分别记录主机提交、GPU 执行和同步等待，用相同周期的正常请求作对照。现有计时无法区分三者。""")
qa = list(map(json.loads, (folder / "final-quality.jsonl").open()))
assert len(qa) == 8
res = [[x for x in qa if x["v"] == v] for v in ["base-1", "new-1"]]
assert all(
    x["name"] == y["name"] and x["prompt_hash"] == y["prompt_hash"]
    for x, y in zip(*res)
)
fails = lambda tag: {
    line.split(" - ")[0]
    for line in (logs / (tag + ".log")).read_text().splitlines()
    if line.startswith(("FAILED tests/", "ERROR tests/"))
}
assert fails("d5suite") == fails("d3suite")
suite = (logs / "d5suite.log").read_text().splitlines()[-1]
counts = {
    k: v for v, k in re.findall(r"(\d+) (passed|failed|skipped|deselected)", suite)
}
assert "15 widths pass" in (logs / "d5ext.log").read_text()
add(f"""
## 验证和复现

- 固定深度 1 另测四道结构化问答，两版的输出有 {sum(x["text"] == y["text"] for x, y in zip(*res))}/4 相同。直接按 JSON 解析并对照标准答案，上一版和新版分别通过 {sum(x["ok"] for x in res[0])}/4、{sum(x["ok"] for x in res[1])}/4。平方数回答多包了一层对象，城市列表带 Markdown 围栏。此处比较实现差异，样本不足以证明总体质量。
- 98 项专项测试通过。默认测试 {counts["passed"]} 项通过，{counts["failed"]} 项失败，{counts["skipped"]} 项跳过，{counts["deselected"]} 项未选择。按 pytest 用例标识比对，失败清单与前一轮完全相同。git diff --check 通过。Ruff 报告的两处 E731 是 main 已有的 lambda 赋值。
- 补丁基于本地 main（5872dbca），包括此前的 M1 Max 独立 Top-K 选择、本次 3-bit 验证窗口内核和对应测试。它不含其他预填充和量化投影改动，单独应用时性能可能不同。已对干净的源码文件检查并应用补丁，逐字节核对与工作区一致。另在打过补丁的独立源码中，检查 2 至 16 行的全部窗口，包括部分行有效的情况，与原内核及逐行计算逐位比对。
- 工作区已有改动，无需重新应用补丁。没有修改模型文件或已运行的全局服务，没有提交或推送。已启动的进程要重新载入本地代码后才会生效。
- 原始数据位于项目的 `.dev/results/d5/`，日志在 `.dev/logs/d5*`。CSV 记录初选、main、正式对照与长输出复测的全部正式轮次。复测时在项目根目录执行以下命令，使用尚未占用的标签。第一条重新采集项目内置样本的中间值。

```sh
.dev/run python -u .dev/d5/capture.py capture2 --profiles code_python novel_en --variants base-1 base-2 base-3 --reps 0 --checks 0
.dev/run python -u .dev/d5/final.py checkshort --profiles code_python novel_en --variants new-1 base-1 new-2 base-2 new-auto base-auto --reps 4 --checks 1 --quality new-1 base-1
.dev/run python -u .dev/d5/long.py checklong --profiles code_python novel_en --variants new-1 base-1 --tokens 384 --reps 4 --checks 0
```
""")
(folder / "report.md").write_text("\n".join(lines))
with (folder / "trials.csv").open("w", newline="") as f:
    fields = [
        "experiment",
        "profile",
        "variant",
        "trial",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "gen_tps",
        "tpot_ms",
        "ttft_ms",
        "peak_memory_bytes",
        "prompt_hash",
        "sha",
        "cycle_count",
        "cycle_ms_p50",
    ]
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for tag, group in [
        ("engine", pre),
        ("main", main),
        ("final", final),
        ("confirm", long),
    ]:
        for sample in sorted(
            [q for rr in group.values() for q in rr],
            key=lambda r: (r["profile"], r["trial"], r["variant"]),
        ):
            rec = {**sample, "experiment": tag}
            if "cycles" in rec:
                rec.update(
                    cycle_count=len(rec["cycles"]),
                    cycle_ms_p50=median(q[0] for q in rec["cycles"]),
                )
            writer.writerow(rec)
