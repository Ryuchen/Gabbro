from evalpc import *
import pstats
from itertools import chain
import math

requests, c, symbols = pc()
d = list(summarize("profile")) + list(summarize("compare"))
raw = read("compare")


def pick(run, prof, mode):
    return [
        x for x in d if x["run"] == run and x["profile"] == prof and x["mode"] == mode
    ]


def med(xs, k):
    return median(x[k] for x in xs)


def delta(x, y):
    return f"{(y / x - 1):+.2%}"


def win(a, b, k, better=1):
    assert [x["trial"] for x in a] == [x["trial"] for x in b]
    return sum((y[k] - x[k]) * better > 0 for x, y in zip(a, b))


for r in d:
    i = r["serial"]
    if r["mode"] == "sample":
        for name in [
            "python",
            "mlx",
            "binding",
            "driver",
            "malloc",
            "other",
            "not-running",
        ]:
            r[name + "_samples"] = sum(
                c[i, p, name] for p in ["gpu", "queued", "empty"]
            )
        r["python_gpu_overlap"] = c[i, "gpu", "python"]
    if r["run"] == "compare":
        hits = raw[i - 1]["hits"]
        r["rust_launch_hits"] = hits[0]
        r["rust_cache_hits"] = hits[2]
with (root / "trials.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in d for k in row)))
    w.writeheader()
    w.writerows(d)
groups = ["code_python", "novel_en"]
labels = ["Python 代码续写", "英文续写"]
note = []
add = note.append
add("""# oMLX 单请求 Decode 中的 Python 开销与 Rust 局部改写

2026-12-12 · Apple M1 Max 24 核 GPU、64 GiB 统一内存 · Qwen4-35B-A3B-oQ3e-mtp 95e250a45e26 · MLX 0.32.5 · oMLX 0.8.6rc1 · CPython 3.11

本次只评估固定 MTP 深度 1 的单请求 Decode。两种输入均为 1025 tokens，输出 192 tokens，FP16 激活，PLE 映射 SSD，预填充分块 2048，温度 0，前缀缓存零命中。在项目隔离环境直接调用 VLMBatchedEngine。绕过 HTTP，无法据此估计改写 Web 服务、并发或长上下文的收益。

## 1. 推理线程在哪里执行

对两组输入各测三次。独立线程在 MTP 验证函数入口到返回之间，以随机间隔采样推理线程状态和程序计数器。Mach 标记为 running 的样本按所在二进制映像分类。仅反映当前指令所在位置，未追溯完整调用栈。运行状态包括可运行但尚未获得 CPU 的时刻，采样也可能影响线程调度。

| 分类 | 样本 | 运行状态占比 |
|---|---:|---:|""")
cnt = Counter()
for (i, p, k), n in c.items():
    cnt[k] += n
active = cnt.total() - cnt["not-running"]
for k, title in zip(
    ["python", "mlx", "binding", "driver", "malloc", "other"],
    [
        "CPython 运行时与内置函数",
        "MLX 原生库",
        "MLX Python 绑定",
        "Metal、AGX、IOGPU 与 IOKit",
        "系统分配器",
        "其余系统库、其他扩展及未解析地址",
    ],
):
    add(f"| {title} | {cnt[k]:,} | {cnt[k] / active:.1%} |")
add(f"""
共 {cnt.total():,} 个样本，其中 {active:,} 个为运行状态。其余 {cnt["not-running"]:,} 个不能全部算作 GPU 等待。运行状态中，{symbols["_PyEval_EvalFrameDefault"]:,} 个样本（{symbols["_PyEval_EvalFrameDefault"] / active:.1%}）直接落在 CPython 字节码解释循环函数中。不能把整个 CPython 或绑定成本视为改写后可回收的时间。

将采样点与同一进程的 Metal 命令缓冲区起止时间对齐。6,015 个 CPython 样本中，4,939 个（82.1%）与 Metal 执行区间重叠，467 个发生在已有提交等待执行时，609 个发生在无已提交工作的空档。重叠可能包含 GPU 抢占。空档里的 Python 工作也未必阻塞下一次 GPU 提交。这些数据不能直接换算成提速上限。

| 输入 | 无程序计数器采样 tok/s | 采样时 tok/s | 无采样 CPU ms/周期 | 无采样总 ms/周期 |
|---|---:|---:|---:|---:|""")
assert (
    active,
    cnt["python"],
    sum(n for (i, p, k), n in c.items() if k == "python" and p == "gpu"),
) == (19299, 6015, 4939)
for prof, name in zip(groups, labels):
    a, b = [pick("profile", prof, m) for m in ["plain", "sample"]]
    add(
        f"| {name} | {med(a, 'tps'):.1f} | {med(b, 'tps'):.1f} | {med(a, 'cpu'):.2f} | {med(a, 'ms'):.2f} |"
    )
add("""
另用 cProfile 对每份输入的 20 个验证周期单独计数，不用于测速。每份均出现 10,220 次 live_rows._LiveKernel.__call__ 和 1,405 次 cached_per_module。前者的函数自耗时包含进入 MLX 原生调用的成本，不能全部归给 Python。

## 2. 保留相同 MLX 和 Metal 后的 Rust 实测

用本机 rustc 1.100.1 编译独立动态库，通过 CPython C API 接入。Rust 负责普通行数下内核分发和模块缓存命中时的对象身份比较。保留 Python 的窗口状态查询、缓存未命中处理、动态行分支与其他模型逻辑。原型同时减少了缓存检查中的临时对象，因此差异包含实现方法的影响。依然有 GIL 和 Python 对象交互，不能代表整套原生推理引擎。

同一个模型进程内交替正反顺序，先各预热一次，再各测六次。两边保留相同 Metal 时间戳及进程计数器，不运行程序计数器采样和 cProfile。gen_tps 计时从首 token 后开始。CPU 和周期指标先取各请求内的周期中位数，再取六次请求的中位数。指令为进程级计数，单位百万条。

| 输入 | 原版 tok/s | Rust tok/s | 中位数差异 | Rust 更快 | CPU ms/周期 | 进程指令/周期 | 验证 ms/周期 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for prof, name in zip(groups, labels):
    a, b = [pick("compare", prof, m) for m in ["plain", "rust"]]
    if not a or not b:
        continue
    pair = lambda k: f"{med(a, k):.2f} → {med(b, k):.2f}"
    add(
        f"| {name} | {med(a, 'tps'):.2f} | {med(b, 'tps'):.2f} | {delta(med(a, 'tps'), med(b, 'tps'))} | {win(a, b, 'tps')}/{len(a)} | {pair('cpu')} | {pair('inst')} | {pair('ms')} |"
    )
    print(note[-1])
    print(
        "per-pair",
        [round(y["tps"] - x["tps"], 1) for x, y in zip(a, b)],
        "cpu wins",
        win(a, b, "cpu", -1),
        "instr wins",
        win(a, b, "inst", -1),
    )
add("""
| 输入 | 版本 | 按轮次的 tok/s | 超过 40 ms 的验证周期数 |
|---|---|---|---:|""")
for prof, name in zip(groups, labels):
    for mode, title in [("plain", "原版"), ("rust", "Rust")]:
        rows = pick("compare", prof, mode)
        add(
            f"| {name} | {title} | {' / '.join(str(x['tps']) for x in rows)} | {sum(x['slow'] for x in rows)} |"
        )
add("""
两组各自的首轮 Rust 请求分别降至 54.8 和 53.7 tok/s。没有剔除这些数据。实验只控制了模型、输入、测量方式和切换顺序，没有控制整机后台负载。以下按 12 对逐轮比较，并用所有请求的输出 token 总量除以首 token 后的生成总时间。这个汇总量对慢请求更敏感。""")
base = [x for x in d if x["run"] == "compare" and x["mode"] == "plain"]
rust = [x for x in d if x["run"] == "compare" and x["mode"] == "rust"]


def total(mode):
    rows = [r for r in raw if r["trial"] and r["variant"].endswith(mode)]
    return sum(r["completion_tokens"] for r in rows) / sum(
        r["e2e_latency_s"] - r["ttft_ms"] / 1000 for r in rows
    )


add(f"""
Rust 的请求速度更快 {win(base, rust, "tps")}/12，进程指令数中位数较少 {win(base, rust, "inst", -1)}/12。全部请求合并折算约 {total("plain"):.2f} → {total("rust"):.2f} tok/s。样本量和波动均不支持稳定提速的结论，也不能判断低值由 Rust 导致。""")
for prof in groups:
    x = [r for r in chain(read("profile"), raw) if r["trial"] and r["profile"] == prof]
    assert (
        len(
            {
                (r["prompt_hash"], r["sha"], tuple(tuple(z[2:4]) for z in r["cycles"]))
                for r in x
            }
        )
        == 1
    )
    assert all(
        not r["cached_tokens"]
        and r["completion_tokens"] == 192
        and r["prompt_tokens"] == 1025
        for r in x
    )
    if len(x) != 18:
        sys.exit("pending")
    stat = pstats.Stats(str(root / ("profile-" + prof + ".prof"))).strip_dirs().stats
    assert (
        stat["live_rows.py", 91, "__call__"][0] == 10220
        and stat["module_cache.py", 48, "cached_per_module"][0] == 1405
    )
assert all(
    x["hits"][0] > 50000 and x["hits"][2] > 7000
    for x in raw
    if x["variant"].endswith("rust")
)
add("""
所有正式轮次均保留。每份输入的生成文本哈希、逐周期草稿深度和接受数量一致。每次 Rust 请求确认启用了两项原型。另测了缓存更新、训练状态、动态行窗口及暂停窗口。原型只在隔离基准中使用，未修改项目生产代码、模型、在线服务或全局配置。

## 3. 建议

保留 Python 服务层。若继续投入原生代码，优先把多个逐层操作合并到一次原生调用，减少跨语言调用和计算图构造开销。先验证能否提前下一批 Metal 工作的提交，再评估整体迁移。低并发下，单独改写 HTTP 层无法改变本次测得的模型内部工作。

原始数据在项目内的 `.dev/results/d7/`，实验脚本在 `.dev/d7/`。CSV 含 12 条采样对照和 24 条 Rust 对照。cpu 为推理线程 CPU 用时，proc 为进程 CPU 用时，gpu、queued、empty 为本进程 Metal 执行、排队和无提交的时间。各列为独立中位数，不能直接相加。采样计数仅对 sample 行有效。""")
(root / "report.md").write_text("\n".join(note) + "\n")
