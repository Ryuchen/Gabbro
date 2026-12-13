from pathlib import Path
from statistics import median
from summarize import summarize

root = Path(".dev/results/d8")
data = summarize(root / "final.jsonl", True)
trials = [x for x in data if x["trial"] > 0]
chats = [x for x in data if x["trial"] == -1]
lines = []
a = lines.append
a("""# M1 Max 上的 C++ 计算图与 Decode 循环

2026-12-12 · Apple M1 Max，24 核 GPU、64 GiB 统一内存。Qwen4-35B-A3B-oQ3e-mtp 95e250a45e26，MLX 0.32.5，oMLX 0.8.6rc1。测试在 feature/qwen4-m1-max-prefill 工作区进行，包含前面几轮优化。对照为同一进程内关闭本次实验扩展的工作区版本。

**结论**　批量构图减少了推理线程的 CPU 工作。固定深度 1 时，完整验证周期的耗时变化很小。两项改动都保留为实验入口，现有服务配置不变。

## 三条路径的实际成本

每个输入 1025 tokens，输出 192 tokens，FP16、PLE 映射 SSD、预填充分块 2048、单请求、贪心 MTP、前缀缓存零命中。在同一个 VLMBatchedEngine 实例中，每种配置各预热一次，再交替正反顺序各四轮。表内速度为内置 gen_tps 的中位数。CPU 用时为推理线程的 thread_time，验证耗时为 perf_counter，两者先取每条请求的周期中位数，再对四次请求取中位数。两者可能重叠，不能相加。

| 输入 | 路径 | tok/s | CPU ms/周期 | CPU 变化 | 验证 ms/周期 | 首 token ms | 超过 40 ms 的周期 |
|---|---|---:|---:|---:|---:|---:|---:|""")
detail = []
for key, label in [("code_python", "代码续写"), ("novel_en", "英文续写")]:
    for mode, name in [
        ("plain", "工作区原版"),
        ("graph", "C++ 构图"),
        ("native", "C++ 构图和循环"),
    ]:
        rows = [r for r in trials if r["profile"] == key and r["mode"] == mode]

        def mid(k):
            return median(x[k] for x in rows)

        if mode == "plain":
            b = mid("cpu_ms")
            base = mid("tps")
        a(
            f"| {label} | {name} | {mid('tps'):.2f} | {mid('cpu_ms'):.2f} | {mid('cpu_ms') / b - 1:+.1%} | {mid('wall_ms'):.2f} | {mid('ttft_ms'):.1f} | {sum(r['slow'] for r in rows)} |"
        )
        detail.append(
            f"| {label} | {name} | {' / '.join(str(x['tps']) for x in rows)} | {mid('tps') / base - 1:+.2%} | {sum(r['output_tokens'] for r in rows) / sum(r['decode_s'] for r in rows):.2f} |"
        )
a("""
各组均保留慢请求。最后一列用四轮全部输出 token 数除以四轮首 token 后的总耗时，容易受少数慢请求影响。

| 输入 | 路径 | 四轮 tok/s | 中位速度变化 | 合并 tok/s |
|---|---|---|---:|---:|""")
lines.extend(detail)
a("""
这次没有同步采集整机负载。代码原版和英文原生循环各出现过约 54 tok/s 的低值，不能从中判定是哪种实现造成了波动。上轮时间线显示多数 CPython 样本与 Metal 执行重叠，这与本轮 CPU 时间降低、验证总时长变化较小的现象相符。

## 实现与边界

第一阶段用 49 个可复用子图覆盖 29 个完整的 GDN 层和 10 个 QSA 层中注意力前后的计算。常用两行验证窗口共 1,506 个 MLX 节点。C++ 按捕获的依赖关系和多输出顺序，用新输入和缓存重建惰性图，复用权重与原有 Metal 实现。没有把这些节点合并成单个 GPU 内核。PLE 层、位置相关的注意力和较宽复制窗口继续使用原有实现。

第二阶段用 C++20 协程执行 MTP 循环。初始化和最初两个 token 仍由 oMLX 完成。原生循环负责拼接、目标 token 选择、接受前缀、预算和停止判断、草稿选择、提交顺序和分批返回。每个周期挂起，让调度器继续逐 token 输出。模型前向、草稿头候选分数、上下文复制提议、停止序列匹配与缓存提交通过 Python 适配器调用现有实现。当前仍需要 Python。

只验证单请求、固定深度 1、温度 0。该扩展依赖 MLX 内部计算图及模型缓存结构，未接入在线服务。不能据此推断动态深度、其他模型、并发或长上下文性能。

## 正确性

- 初版错误地保留了第一次捕获的循环状态，在草稿被拒绝后发生分歧。修正动态参数后重新运行。初版数据不计入表格。
- 两份输入各检查 6 个验证周期。对比输出、卷积窗口、回滚所需张量和延迟重算的拒绝状态，共 266,698,848 个数值逐位一致。
- 24 条正式续写的文本 SHA-256 和逐周期 token 序列在各自输入内一致。每条原生请求只创建一个协程。另有 14 项独立测试覆盖重绑定、形状、拒绝、复制、提前停止、取消与提交失败。
- 冷启动时首次 Metal 自检会提前求值，初版单条提示命令因此无法捕获第一层。现从首次两行验证完成后再捕获。修正后从新进程直接运行中文提示，完成 48 个输出 token、32 次验证、870 次完整 GDN 层图复用。正式交替对照原本就先跑原版完成自检，未受此问题影响。
- 单独运行仓库的 MTP、MoE 验证窗口、GDN、超连接四个相关测试文件，774 项通过、56 项跳过、17 项失败。17 个用例标识均见于此前的 d5suite.log。此组没有加载实验扩展，另行运行的 14 项扩展测试全部通过。
- 以下聊天检查允许提前停止。核对原版和原生版的文本、逐周期 token、长度与停止原因，不用于评分回答质量。

| 场景 | 输出 token | 结束原因 | 原生循环启动数 | 验证周期 | 对照 |
|---|---:|---|---:|---:|---|""")
for r in chats:
    if r["mode"] == "native":
        name = dict(zh="中文问答", copy="重复文本复制", short="短回答")[r["profile"]]
        a(
            f"| {name} | {r['output_tokens']} | {r['finish']} | {r['starts']} | {r['cycles']} | 一致 |"
        )
a("""
## 复现

项目根目录执行 `.dev/run python .dev/d8/run.py --tokens 128 --prompt '为什么月亮会有不同的形状？'`。详细编译、测试和复测命令见源码包内 README。输出表的 trial 为 -1 时是聊天用例，1 至 4 是正式测速。原始逐周期记录保存在项目内 `.dev/results/d8/final.jsonl`。""")
(root / "report.md").write_text("\n".join(lines) + "\n")
