from check import read, stat, results
from collections import Counter
import sys
import re

all_rows = read("mainedit") + read("finaledit") + read("normal")
lines = []
add = lines.append
add("""# M1 Max 单请求 Decode 第二轮实测

2026-12-12 · Apple M1 Max，24 核 GPU、64 GiB 统一内存。oMLX 0.8.6rc1，MLX 0.32.5，模型为 `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`，版本 `95e250a45e26`。

## 哪些任务能提速

当输出大段沿用输入时，ContextCopy 可以从原文取出 7 或 15 个候选 token，连同当前 token 一次验证 8 或 16 行。本轮让同一组 GPU 线程在多行间复用解码后的量化权重。普通续写很少遇到这种机会，不能用编辑任务的数字预测日常问答的速度。

| 任务 | 输入 / 输出 tokens | 本地 main | 上一版 | 本轮 | 相对上一版 | 本轮更快 | 两版文本相同 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
raw = []
widths = []
for profile, display in [
    ("python", "Python 函数改名"),
    ("json", "JSONL 商品改名"),
    ("novel_en", "英文续写"),
    ("code_python", "Python 续写"),
]:
    sub = [r for r in all_rows if r["profile"] == profile]
    assert len({r["prompt_hash"] for r in sub}) == 1 and not any(
        r["cached_tokens"] for r in sub
    )
    if profile in ("python", "json"):
        assert (
            all(r["correct"] and r["text"] for r in sub)
            and len({r["sha"] for r in sub}) == 1
        )
    groups = {
        v: sorted([x for x in sub if x["variant"] == v], key=lambda x: x["trial"])
        for v in ("main", "stock", "tile")
    }
    a, b = groups["stock"], groups["tile"]
    assert len(a) == len(b) == 4
    main = f"{stat(groups['main']):.2f}" if groups["main"] else "—"
    wins = sum(x["gen_tps"] < y["gen_tps"] for x, y in zip(a, b))
    eq = sum(x["text"] == y["text"] for x, y in zip(a, b))
    add(
        f"| {display} | {a[0]['prompt_tokens']} / {a[0]['completion_tokens']} | {main} | {stat(a):.2f} | {stat(b):.2f} | {stat(b) / stat(a) - 1:+.1%} | {wins}/4 | {eq}/4 |"
    )
    for v, label in [("main", "main"), ("stock", "上一版"), ("tile", "本轮")]:
        rr = groups[v]
        if not rr:
            continue
        samples = " / ".join(str(x["gen_tps"]) for x in rr)
        raw.append(
            f"| {display} | {label} | {samples} | {stat(rr, 'tpot_ms'):.2f} | {stat(rr, 'ttft_ms'):.1f} |"
        )
    c = Counter()
    for x in b:
        c.update(x["widths"])
    widths.append(f"| {display} | {c['8']} | {c['16']} | {sum(c.values())} |")
add("""
速度为项目内置基准的 gen_tps 中位数，单位 tok/s。比较上一版和本轮时，在同一模型进程内交替顺序，每组预热一次，再各测四次。对照组仅让 8、16 行回到原分组方式，保留前几轮的其他优化。单独从本地 main（`5872dbca`）导出源码并重建 attention 扩展，在相同机器和设置下单独运行作参照。main 与本轮之间包含多轮改动，不能把总差值都归给本轮。

两道编辑题分别只改第一个函数名和第一条记录的商品名。每道题都有三个版本各四次正式输出，同一道题的 12 份输出逐字符相同，均与各自的预期答案开头一致。测试在 256 个 token 截止，未检查其后的内容。续写没有唯一答案，自动 MTP 会按耗时选择深度，表中另列每对文本是否完全相同。

## 实际走到长窗口的次数

| 本轮四次请求合计 | 8 行 | 16 行 | 记录的验证轮数 |
|---|---:|---:|---:|""")
add("\n".join(widths))
add("""
计数来自 MTP 链式验证入口，包含不同宽度的轮次。生产代码仅在 Apple M1 Max、FP16、量化分组 64 且满足现有快速路径时启用。5 位 2048→8192 投影每组处理两行，6 位同尺寸和 8 位 2048↔4096 投影每组处理四行。其他宽度沿用上一版。没有改变模型权重、采样或自动深度选择。

## 原始数据

| 任务 | 版本 | 四轮生成速度 tok/s | 后续每 token 耗时中位数 ms | 首 token 耗时中位数 ms |
|---|---|---|---:|---:|""")
add("\n".join(raw))
add("""
测试直接调用项目内的 VLMBatchedEngine，单请求，FP16 激活，自动 MTP，PLE 使用 SSD 映射，预填充分块 2048，温度 0，所有请求前缀缓存命中为零。未计 HTTP 传输。项目使用输出 token 总数除以首 token 之后的耗时计算 gen_tps，计算每 token 耗时时分母则减一。

## 其他方案

- 在 1025 token 输入、128 token 输出下，三轮自动深度对照的英文和 Python 续写中位数为 69.7、71.3 tok/s。加快初始接受率更新后为 69.7、67.8，平滑深度耗时后为 67.7、67.2。未改自动深度策略。
- 固定深度 2 时，调整草稿和主模型词表投影的分组后，英文从 66.9 到 66.9，Python 从 68.1 到 62.8 tok/s。单算子改善未转化成整机收益，未采用。
- PLE 常驻内存另起进程测试，自动深度下英文和 Python 中位数为 68.0、66.9 tok/s。两次实验记录到的 MLX 峰值约为 18.0 和 29.9 GiB。常驻实验期间系统交换空间用量从约 1.7 升至 4.6 GiB。系统统计覆盖所有进程，无法仅归因于模型。保留 SSD 映射。
- 固定深度 1 的一次分析中，验证周期耗时中位数为 24.12 ms，PLE 主机调用为 1.10 ms，其中取表为 0.40 ms。它们是嵌套的主机侧计时，可能包含等待 GPU 的时间。
""")
fixed = read("fixed")
assert len({r["prompt_hash"] for r in fixed + sub}) == 1
assert all(not r["cached_tokens"] for r in fixed)
a, b = ([x for x in fixed if x["variant"] == v] for v in ("stock", "tile"))
assert len(a) == len(b) == 6
pairs = sum(x["sha"] == y["sha"] for x, y in zip(a, b))
add(f"""## 普通 Python 续写的复查

在自动模式的四组对照中，上一版和本轮每组输出都不同。两版各自记录到的 8 行和 16 行窗口均为零，不能把测到的速度差归因于新分组。将相同输入的 MTP 草稿深度固定为 1，预热后再交替测六轮，配对输出相同 {pairs}/6。

| 固定深度 1 | 六轮生成速度 tok/s | 中位数 tok/s | 后续每 token 耗时中位数 ms |
|---|---|---:|---:|
| 上一版 | {" / ".join(str(x["gen_tps"]) for x in a)} | {stat(a):.2f} | {stat(a, "tpot_ms"):.2f} |
| 本轮 | {" / ".join(str(x["gen_tps"]) for x in b)} | {stat(b):.2f} | {stat(b, "tpot_ms"):.2f} |

这组对照用于检查相同文本的测速波动。固定深度改变了推理策略，不能直接替代自动模式的观测值。普通续写仍未稳定达到 80 tok/s。
""")
logs = results.parents[1] / "logs"


def failures(content):
    return {
        row.split(" - ")[0]
        for row in content.splitlines()
        if row.startswith(("FAILED tests/", "ERROR tests/"))
    }


def counts(content):
    return dict(
        (key, int(count))
        for count, key in re.findall(
            r"(\d+) (passed|failed|skipped|deselected|errors?)\b",
            content.strip().splitlines()[-1],
        )
    )


suite = (logs / "d3suite.log").read_text()
prior = (logs / "d2suite.log").read_text()
focused = (logs / "d3focused.log").read_text()
assert failures(suite) == failures(prior) and len(failures(suite)) == 77
assert failures(focused) <= failures(prior)
f, s = counts(focused), counts(suite)
assert "passed" in f and "passed" in s
add(f"""## 回归检查

- 新增四个 FP16 组合，对照逐行计算检查输出每一位是否相同。
- 相关测试通过 {f["passed"]} 项，失败 {f.get("failed", 0)} 项。默认测试通过 {s["passed"]} 项，失败 {s["failed"]} 项，跳过 {s["skipped"]} 项，另有 {s["deselected"]} 项未选择。按 pytest 用例标识逐项对照，失败集合与上一轮相同。
- `git diff --check` 通过。Ruff 在 `row_exact_qmv.py` 中报告一处原有的 SIM300，本地 main 中同样的表达式位于第 737 行。
- 本轮源代码在 `omlx/patches/row_exact_qmv.py`，测试在 `tests/test_row_exact_qmv.py`。没有向已运行的全局服务部署。

相关测试中的已知失败是 `test_batched_decode_stops_at_sixteen_rows_on_nax[16-1024-mma]`，预期 `mma`，本机选择了 `m1_mma`。

## 本机复测

在项目根目录执行以下命令，复测时用未使用过的结果名。临时 main 副本已清理，如需重建，可执行 `sh .dev/d3/baseline.sh`，再执行 `.dev/run python -u .dev/d3/main.py main_again 4`。所有记录保存在项目内。正式实测文件名为 `mainedit.jsonl`、`finaledit.jsonl`、`normal.jsonl`、`fixed.jsonl`，位于 `.dev/results/d3/`。对照脚本中的 stock 只关闭本轮新增的长窗口分组，tile 使用当前工作区的真实选择逻辑。

```sh
.dev/run python -u .dev/d3/verify.py edit_again 4
.dev/run python -u .dev/d3/normal.py normal_again 4
.dev/run python -u .dev/d3/fixed.py fixed_again 6
.dev/run python .dev/d3/check.py edit_again normal_again
.dev/run python .dev/d3/check.py fixed_again
```
""")
(results / "report.md").write_text("\n".join(lines))
