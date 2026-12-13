from collections import defaultdict
from stats import normal, cases, group, median, D, load, csv, json
from gaps import gapstats
from intervals import profile

out = D / "results/d4"
lines = []


def add(s):
    lines.append(s)


def med(rr, k):
    return median(x[k] for x in rr)


def speeds(rr):
    return " / ".join(str(x["gen_tps"]) for x in rr)


def pairs(a, b):
    assert [r["trial"] for r in a] == [r["trial"] for r in b]
    assert all(
        x["prompt_hash"] == y["prompt_hash"] and x["sha"] == y["sha"]
        for x, y in zip(a, b)
    )
    return sum(x["gen_tps"] > y["gen_tps"] for x, y in zip(a, b))


def row(rr, base, label):
    w = "—" if base is rr else f"{pairs(rr, base)}/{len(rr)}"
    add(
        f"| {label} | {speeds(rr)} | {med(rr, 'gen_tps'):.2f} | {med(rr, 'tpot_ms'):.2f} | {w} |"
    )


def head():
    add(
        "| 配置 | 逐轮 tok/s | 中位 tok/s | 中位 ms/token | 快于对照 |\n|---|---|---:|---:|---:|"
    )


buf = normal()
wg = group(cases("windows"), ["variant"])
lg = group(cases("layers"), ["variant"])
cg = group(cases("confirm"), ["profile", "variant"])
assert (
    len(cases("windows")) == 25
    and len(cases("layers")) == 16
    and len(cases("confirm")) == 24
)
assert len(buf) == 28
assert all(
    x["cached_tokens"] == 0
    and x["prompt_tokens"] == 1025
    and x["completion_tokens"] == 128
    for name in ["windows", "layers", "confirm"]
    for x in cases(name)
)
for depth in "12":
    assert len({x["sha"] for x in buf if x["mode"] == depth}) == 1
add("""# M1 Max 单请求 Decode 第三轮研究

2026-12-12 · Apple M1 Max，24 核 GPU、64 GiB 统一内存。oMLX 0.8.6rc1，MLX 0.32.5，Qwen4-35B-A3B-oQ3e-mtp（95e250a45e26）。对照为包含前两轮优化的本地工作区，分支 feature/qwen4-m1-max-prefill，基于 5872dbca。

本轮只测普通续写。单请求，FP16 激活，PLE 映射 SSD，预填充分块 2048，温度 0，输入 1025 tokens，输出 128 tokens，前缀缓存零命中。在项目内直接调用 VLMBatchedEngine。各测试组都先预热一次，正式轮次全部保留。使用内置 gen_tps 和 tpot_ms，前者分子为 128，后者分母为 127。两者计时均从首 token 后开始。

**结论**　现有配置保留。普通续写仍在约 70 tok/s。打包 Top-K 在 17 组同输入、同输出对照中赢了 13 组，但各组的中位数增幅均不足 1%。只看独立复测的 12 组，按总输出数除以总生成耗时计算，当前版本约为 69.11 tok/s，候选约为 67.63 tok/s（由每轮 tpot_ms 反推）。候选中有两次较慢的测量，不能确定由哪一环引起。本轮没有修改项目源代码、服务或权重。

## 1. MoE 完整模型对照

Python 续写，固定 MTP 深度 1，五种配置在同一进程轮换先后顺序，每组五次。只替换多行验证路径，40 层全部覆盖。下表每组输入和输出的 SHA-256 都与对照一致。""")
head()
for key, label in [
    ("base", "当前工作区"),
    ("g", "Gate/Up 每组 2 → 8 个 SIMD 组"),
    ("d", "Down 每个 SIMD 组 4 → 8 行"),
    ("k", "FP16 概率与专家编号打包选择 Top-K"),
    ("gdk", "以上三项合用"),
]:
    row(wg[key + "-1",], wg["base-1",], label)
add("""
首次试验在进程中全局切换 Gate/Up 启动参数，固定深度也产生了不同文本，已中止。上表为重新限定到验证窗口后的独立实验。微基准还测试了 3-bit 权重按 16 位读取。合并跨字节分量的两种写法出现少量 FP16 位差，已淘汰。保留逐项运算顺序的写法在常用窗口中没有持续优势。

## 2. Top-K 复测

深度 1 下中位数最高的候选，改用固定深度 2 和两份输入复测。每组预热一次，然后各交替六轮。各输入内对照与候选输出相同。
""")
head()
for p, label in [("novel_en", "英文"), ("code_python", "Python")]:
    a = cg[p, "base-2"]
    b = cg[p, "k-2"]
    row(a, a, label + "，当前版本")
    row(b, a, label + "，打包 Top-K")
add("""
## 3. Metal 提交策略

每个上限各自启动进程，以相同的 Python 续写运行三次。每次都采集 Metal 命令缓冲区的 GPU 开始和结束时间。空档指本进程已记录的命令缓冲区未覆盖的时段。覆盖率不代表 GPU 算力利用率。各上限之间的轻微速度差可能包含运行顺序和系统状态的影响。

| MTP 深度 | MLX_MAX_OPS_PER_BUFFER | 逐轮 tok/s | 中位 tok/s | 有内核标签的缓冲区 | GPU 时间覆盖率 |
|---:|---|---|---:|---:|---:|""")
bs = group(buf, ["tag", "mode"])
for m in ("1", "2"):
    for tag in ("default", "16", "64", "128"):
        rr = bs["d4op" + tag, m]
        add(
            f"| {m} | {'默认' if tag == 'default' else tag} | {speeds(rr)} | {med(rr, 'gen_tps'):.2f} | {med(rr, 'buffers')} | {med(rr, 'busy'):.2f}% |"
        )
add("""
另测 Qwen4 在模型层之间调用 mx.async_eval 的频率，固定深度 1。两数分别是开头逐层提交的层数和后续按层编号取模的间隔。""")
head()
for k in ("6x3", "1x1", "2x4", "6x8"):
    row(
        lg[k + "-1",],
        lg["6x3-1",],
        k.replace("x", " / ") + ("，默认" if k == "6x3" else ""),
    )
add("""
## 4. 专家重复与实际加速

单独捕获每个验证窗口中每一层的专家编号。每行从 256 个专家中选 8 个。重复比例等于 1 减去窗口内不同专家数与专家选择次数的比值。共享专家不计入。捕获操作会影响时序，此组不用于比较速度。

| 输入 | 窗口行数 | 层 × 窗口样本 | 重复比例 | 前两行共有专家数均值 | 同一排序位置共有数均值 |
|---|---:|---:|---:|---:|---:|""")
for r in map(json.loads, (out / "reuse.jsonl").open()):
    assert len(r["sizes"]) == 1 and r["active"] == 40
    w, n = next(iter(r["sizes"].items()))
    add(
        f"| {'英文' if r['profile'] == 'novel_en' else 'Python'} | {w} | {n} | {r['duplicate_fraction']:.1%} | {r['pair_mean']:.2f} | {r['aligned_mean']:.2f} |"
    )
add("""
在同布局随机权重上，模拟相邻两行共有 3 个专家和 4 个专家。把重复专家的两次 Gate/Up 计算交给同一组线程，每层耗时中位数分别由 166.57 升至 181.15 µs、由 134.71 升至 148.87 µs。每种配置每轮跑 32 个样本，随机化顺序跑 18 轮，结果逐位比对。这个实现增加了查找和分支成本，仅证明本次实现没有收益。另测四种改变计算顺序的布局，也没有跨场景一致的收益。

## 5. 时间线

把 MLX_MAX_OPS_PER_BUFFER 设为 0 做单独诊断时，每个深度只生成 40 tokens，吞吐降至 35.3、37.6 tok/s。此设置只用于区分内核。深度 1 的 Gate/Up 和 Down 单次中位耗时分别为 95.15 和 54.92 µs，各采到 840 次。深度 2 为 132.67 和 77.33 µs，各 640 次。细分提交有开销，不能直接把这些数字相加预测吞吐。

默认提交的三轮正式计时中，两类反复出现的空档落在 gather_front 和 v_copyfloat32bfloat16 开头的缓冲区之前。下表是已经结束的 GPU 工作与后续提交之间的主机时间，限于这两类空档。标签只描述下一个缓冲区的首个计算管线。
""")
add(
    "| 固定深度 | 每轮验证次数 | 全部 GPU 空档中位数 | gather 前提交等待 | BF16 转换前提交等待 |"
)
add("|---:|---:|---:|---:|---:|")
gg = defaultdict(list)
for r, data in load("d4opdefault"):
    gs = gapstats(r, data)

    def host(k):
        return 1e3 * sum(c for t, c in gs[k])

    gg[r["mode"]].append(
        (
            len(r["cycles"]),
            host("gather_frontfloat16_uint32_int_2"),
            host("v_copyfloat32bfloat16"),
        )
    )
for mode, rr in gg.items():
    n, g, b = map(median, zip(*rr))
    add(
        f"| {mode} | {n} | {med(bs['d4opdefault', mode], 'gap_ms'):.1f} ms | {g:.1f} ms | {b:.1f} ms |"
    )
add("""
补充一次主机和 GPU 时间对齐。下方为同一次测量中与主机函数调用重合的时长。函数存在嵌套，不能叠加，时间上的重合也不能单独证明因果。
""")
for r, data in load("d4time"):
    d = profile(r, data)
    for k, label in [("gather", "gather"), ("bf16", "BF16 转换")]:
        v = d[k]
        top = "，".join(
            f"`{key}` {val:.1f} ms"
            for key, val in v.items()
            if val > 1 and key not in ("total", "layer")
        )
        add(f"- 深度 {r['mode']}，{label} 前共 {v['total']:.1f} ms。{top}。")
add("""
折算到每次验证，固定深度 1 的这两类提交前等待合计约 1.34 ms。对照 70.3 tok/s 即使完全消除约 96 ms，保持其他成本不变，128 个 token 的生成速度也只会到约 74.2 tok/s。这是按测得时间作的假设估算，并非实测成绩或硬件上限。

## 6. 提前提交验证

根据时间线，在 MTP 输入融合完成后、PLE 主机查询返回后，分别或同时提前提交 GPU 计算。各配置只作用于短窗口，固定 MTP 深度 1，Python 续写。各组执行四轮对照。
""")
eg = group(cases("early"), ["variant"])
assert sum(map(len, eg.values())) == 16
head()
for key, label in [
    ("base", "原始提交"),
    ("draft", "草稿输入提前"),
    ("ple", "PLE 提前"),
    ("both", "两者提前"),
]:
    row(eg[key + "-1",], eg["base-1",], label)
add("""
提前提交 PLE 的中位数略高，但只赢了四组中的两组。维持现有调度。下一项更值得测试的是在 3-bit Gate/Up 中减少每个线程重复读取和解包权重的指令，同时保留原始 FP16 舍入顺序。需要先用真实专家路由回放逐位比对，再做固定深度的端到端复测。

## 复测与数据

CSV 包含所有上述常规生成测速的正式轮次，另含默认设置下每个深度的两轮初始采样。按组和输入分别比较，不能跨 MTP 深度直接归因。原始 Metal 时序记录压缩为 .tsv.gz。原始采样、脚本和日志位于项目的 `.dev/results/d4`、`.dev/results/gpu`、`.dev/d4` 和 `.dev/logs`。所有候选仅在独立测试进程中启用。以下命令使用未占用的标签。

```sh
.dev/run python -u .dev/d4/runwin.py repeatwin --profiles code_python --reps 5 --variants base-1 d-1 g-1 k-1 gdk-1 --checks 0
.dev/run python -u .dev/d4/runwin.py repeatk --profiles novel_en code_python --reps 6 --variants base-2 k-2 --checks 0
.dev/run python -u .dev/d4/layers.py repeatlayers --profiles code_python --reps 4 --variants 6x3-1 1x1-1 2x4-1 6x8-1 --checks 0
.dev/run python -u .dev/d4/issue.py repeatearly --profiles code_python --reps 4 --variants base-1 draft-1 ple-1 both-1 --checks 0
.dev/run python .dev/d4/stats.py repeatwin repeatk repeatlayers repeatearly
```
""")
(out / "report.md").write_text("\n".join(lines))
with (out / "trials.csv").open("w", newline="") as f:
    fields = [
        "experiment",
        "profile",
        "depth",
        "variant",
        "trial",
        "gen_tps",
        "tpot_ms",
        "ttft_ms",
        "buffers",
        "busy",
        "prompt_sha256",
        "output_sha256",
    ]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for tag in ["windows", "layers", "confirm", "early", "buffer"]:
        for x in buf if tag == "buffer" else cases(tag):
            v = x.get("variant", x.get("tag"))
            w.writerow(
                dict(
                    experiment=tag,
                    profile=x.get("profile", "code_python"),
                    depth=x.get("mode", v[-1]),
                    variant=v,
                    prompt_sha256=x.get("prompt_hash", x.get("prompt")),
                    output_sha256=x["sha"],
                    **{k: x.get(k) for k in fields[4:10]},
                )
            )
