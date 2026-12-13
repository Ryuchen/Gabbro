"""Rebuild the offline M1 Max profiling summary from the project captures."""

import json
from collections import Counter, defaultdict
from statistics import mean, median

from analyze import load, out, period

groups = defaultdict(list)
depths = defaultdict(list)
profiles = []
lines = []
for tag in ("normal", "long"):
    for r, data in load(tag):
        assert r["completion_tokens"] == 128 and not r["cached_tokens"]
        a = period(data, r["start"], r["first"])[0]
        b = period(data, r["first"], r["last"])[0]
        assert a["unknown"] == b["unknown"] == 0
        assert 0 < a["busy"] <= 100 and 0 < b["busy"] <= 100
        label = (
            "英文续写" if r["profile"] == "novel_en" else "Python"
        ) + f" · {r['prompt_tokens']:,}"
        groups[label].append(
            [
                r["processing_tps"],
                r["ttft_ms"] / 1000,
                r["gen_tps"],
                a["busy"],
                b["busy"],
                b["gap_ms"] / 127,
                b["precommit_ms"] / 127,
                b["buffers"] / 127,
            ]
        )
        profiles.append(
            dict(
                name=label,
                trial=r["trial"],
                pp=r["processing_tps"],
                tg=r["gen_tps"],
                ttft_ms=r["ttft_ms"],
                prefill=a,
                decode=b,
            )
        )
        if tag == "normal":
            for start, end, k, m in r["cycles"]:
                depths[k].append(((end - start) * 1000, m))
        if tag == "long" and r["trial"] == 1:
            origin = r["first"] + 0.50
            for s, e, _, _ in data:
                left = max(s - origin, 0)
                h = min(e - origin, 0.100)
                if h > left:
                    lines.append(
                        f'<rect x="{left * 10000:.3f}" y="0" width="{(h - left) * 10000:.3f}" height="28"><title>{(h - left) * 1e6:.1f} µs</title></rect>'
                    )


def group(k):
    if k == "multi":
        return "多内核缓冲区"
    for name, prefix in [
        ("3-bit 专家矩阵乘", "affine_gather_blocks"),
        ("其他量化矩阵乘", "affine_qmm_t_"),
        ("MoE Gate/Up", "qwen35_moe_gate_up"),
        ("MoE Down 合并", "qwen35_moe_down_combine"),
        ("独立路由相关", "qwen35_moe_router"),
        ("超连接 HC", "qwen4_hc_"),
        ("词表输出投影", "_2048_248320_"),
        ("其他量化矩阵向量乘", "qmv"),
        ("QSA 与注意力", "qsa"),
        ("QSA 与注意力", "attention"),
        ("QSA 与注意力", "sdpa"),
        ("GDN", "gdn"),
        ("GDN", "gated_delta"),
    ]:
        if prefix in k:
            return name
    return "其余内核"


detail = []
for tag in ("isolate", "longdetail"):
    for r, data in load(tag):
        for part, u, v in [("首字前", "start", "first"), ("解码", "first", "last")]:
            info, counts, times = period(data, r[u], r[v])
            assert not counts["?"]
            buckets = Counter()
            for k, ms in times.items():
                buckets[group(k)] += ms
            percentages = {
                k: round(100 * ms / sum(times.values()), 2)
                for k, ms in buckets.most_common()
            }
            print(r["prompt_tokens"], part, r["mode"], percentages)
            detail.append(
                dict(
                    tokens=r["prompt_tokens"],
                    phase=part,
                    mtp=r["mode"],
                    pct=percentages,
                    times_ms=dict(times.most_common()),
                    metrics=info,
                )
            )
micro = defaultdict(list)
for row in (out / "bandwidth.tsv").read_text().splitlines():
    n, c, s, e, name = row.split("\t")
    if "bench_" in name:
        micro[int(n)].append(1000 * (float(e) - float(s)))
assert len(micro) == 10 and all(len(t) == 15 for t in micro.values())
stats = {k: median(v) for k, v in micro.items()}
(out / "metrics.json").write_text(
    json.dumps(
        dict(normal=profiles, diagnostic=detail, bench_ms=stats),
        ensure_ascii=False,
        indent=2,
    )
)


def table(header, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{k}</th>" for k in header)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


summary = []
for label, rows in groups.items():
    pp, ttft, tg, a, b, g, h, n = map(median, zip(*rows))
    print(label, len(rows), pp, ttft, tg, a, b, g, h, n)
    summary.append(
        [
            label,
            len(rows),
            f"{pp:.1f}",
            f"{ttft:.3f} s",
            f"{tg:.1f}",
            f"{a:.1f}%",
            f"{b:.1f}%",
            f"{g:.2f} ms",
        ]
    )


def chart(phase, tokens):
    values = [
        d["pct"]
        for d in detail
        if d["tokens"] == tokens and d["phase"] == phase and d["mtp"] == "1"
    ]
    assert len(values) == 1
    bars = ""
    for name, val in values[0].items():
        if val < 2.0:
            continue
        vs = [v.get(name, 0) for v in values]
        bars += f'<div class="bar"><span>{name}</span><div><i style="width:{max(vs) * 1.8:.2f}%"></i></div><b>{max(vs):.1f}%</b></div>'
    return bars


html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>M1 Max · oMLX GPU 性能剖析</title>
<style>
*{box-sizing:border-box}body{font:16px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#142c3c;background:#f6f7f5;margin:0}main{max-width:1070px;margin:auto;padding:4vw}h1{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:-.04em;line-height:1.28}h2{font-size:23px;margin:36px 0 12px;border-top:1px solid #becaca;padding-top:20px}p{margin:10px 0}small,footer{color:#4d6270}header{color:#007060;letter-spacing:2px;font:600 14px monospace}table{width:100%;border-collapse:collapse;white-space:nowrap;line-height:1.5;font-size:15px}th,td{text-align:right;padding:10px;border-bottom:1px solid #dfe4e5}td:first-child,th:first-child{text-align:left}th{background:#e2ebe9;font-weight:600}.scroll{overflow:auto}td,b,span{font-variant-numeric:tabular-nums}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:26px}.bar{display:grid;grid-template-columns:145px 1fr 54px;font-size:14px;align-items:center;margin-bottom:8px}.bar div{background:#e2e8e8}.bar b{text-align:right}i{display:block;height:10px;background:#007969}article:nth-child(2) i{background:#305d99}svg{width:100%;background:#dfdfd8;fill:#007969;display:block;margin-top:12px}aside{display:flex;justify-content:space-between;font:13px monospace}footer{margin-top:24px;font-size:14px}article{break-inside:avoid}h2{break-after:avoid}@media print{body{background:white}main{padding:0}*{print-color-adjust:exact}table{font-size:12px}th,td{padding:6px}}
</style><main><header>oMLX / METAL · 2026-12-12</header><h1>M1 Max 的推理时间花在哪儿</h1>
<p>Qwen4-35B-A3B-oQ3e-mtp · 24 核 GPU · 64 GiB 统一内存 · MLX 0.32.5 · FP16 · PLE mmap</p>
<p><strong>要缩短长输入的首 token 延迟，先看 QSA 稀疏注意力。要提高生成速度，先看 3-bit 专家计算。</strong> 8K 首字前约 98% 的时间有本进程的 GPU 命令在执行。生成阶段也有约 88%。单独测量专家点积时，大幅缩小权重工作集只带来很小收益。下一轮值得先验证等价的 3-bit 位提取和点积实现。</p>
<h2>01　正常提交下的单请求</h2>"""
html += table(
    [
        "输入 / tokens",
        "轮数",
        "预填充 t/s",
        "首 token",
        "生成 t/s",
        "首字前覆盖",
        "解码覆盖",
        "每步空档",
    ],
    summary,
)
html += (
    """<small>各列取预热后的中位数，无前缀命中，温度 0，生成 128 tokens，MTP 自适应上限 3。计时不含载入、分词和 HTTP。覆盖为 Metal 命令执行区间的并集占墙钟时间的比例，不能表示计算单元利用率。每步空档为解码窗口未覆盖时间除以 127。</small>
<p>8K 第一次正式请求，首 token 后第 500 至 600 毫秒。绿色为 GPU 命令执行区间，浅灰色为空档。</p><svg viewBox="0 0 1000 28" aria-label="100 毫秒 GPU 命令时间线">"""
    + "".join(lines)
    + """</svg><aside><span>500 ms</span><span>550 ms</span><span>600 ms</span></aside>
<h2>02　拆分命令后定位内核</h2><section><article><h3>8K Python · 首字前</h3>"""
    + chart("首字前", 8192)
    + """</article><article><h3>1K 英文 · 解码，固定深度 1</h3>"""
    + chart("解码", 1025)
    + """</article></section>
<small>两图以命令缓冲区时长之和为分母，单独统计含多个内核的缓冲区。显示占比不低于 2% 的类别。固定深度 1，单次预热后各采一轮，生成 20 tokens。拆分会增加提交开销，缓冲区执行也可能重叠。占比用于找热点，不可换算为正常执行的加速比。Gate/Up 包含共享专家及融合的路由工作。</small>"""
)
html += """<p>从短输入切到 8K，首字前耗时最大的单个内核变成 QSA 稀疏注意力（24.3%），其次为专家矩阵乘（20.9%）。1K 固定深度 1、2、3 的解码中，Gate/Up 和 Down 两类内核合计约占 24% 至 28%。</p>
<h2>03　区分权重读取与 3-bit 点积开销</h2>"""
html += table(
    ["独立测试", "GPU 中位耗时", "逻辑流量 / 时间"],
    [
        [label, f"{stats[i]:.4f} ms", f"{n / 1e6 / stats[i]:.1f} GB/s" if n else "—"]
        for label, i, n in [
            ("512 MiB 顺序读取", 2, 2**29),
            ("512 MiB 复制，读写相加", 1, 2**30),
            ("3-bit 连续权重", 3, 224 * 2**20),
            ("3-bit 重用 896 KiB 权重", 4, 0),
            ("3-bit 移除掩码，结果无效", 5, 0),
            ("4-bit 连续权重", 9, 288 * 2**20),
        ]
    ],
)
html += """<p>每个条件 15 次。用项目的量化点积实现处理 262,144 行 × 2,048 列合成权重。3-bit 从 224 MiB 连续读取切到反复读取 896 KiB，耗时只下降约 1.4%。保留连续读取并移除位掩码，耗时下降约 29%。后者会破坏计算结果，仅用于辨别成本。4-bit 处理的权重字节更多却更快，也提示位运算和指令组合值得检查。</p>
<small>带宽由已知逻辑字节数除以 GPU 时间得到，量化权重含 FP16 比例与偏置。M1 Max 本次仅暴露时间戳，未获得硬件 DRAM 流量、缓存命中率或计算单元占用率。控制实验无法精确拆出解包所占比例，也不能推算切换模型量化格式后的性能。</small>
<h2>04　自适应 MTP 与提交空档</h2>"""
html += table(
    ["实际草稿深度", "轮数", "每轮墙钟中位数", "每轮平均接受草稿"],
    [
        [
            k,
            len(ds),
            f"{median(v[0] for v in ds):.1f} ms",
            f"{mean(v[1] for v in ds):.2f}",
        ]
        for k, ds in sorted(depths.items())
    ],
)
html += """<p>1K 两种输入合计 395 轮。深度由控制器自行选择，深度 0 是普通单步。每轮包括主模型验证和下一轮草稿的异步派发，工作会跨轮重叠。不同深度面对的文本不同，不能按这张表直接选固定深度。</p>
<p>8K 按输出 token 平均有约 1.77 ms 未被本进程 GPU 命令覆盖，其中约 0.84 ms 发生在提交下一条执行命令前。空档包括同步、调度及其他系统活动，无法归因于单一 CPU 函数。首轮预热的 8K 首 token 为 33.85 秒，后两次为 11.99、12.07 秒。预热未采集 GPU 计时，额外开销来源尚不明确。</p>
<footer>采集范围为本地 VLMBatchedEngine。模型版本 95e250a45e26，oMLX 工作区基于 5872dbca，含此前 M1 Max 预填充修改。正常组保持默认提交方式，诊断组用 MLX_MAX_OPS_PER_BUFFER=0 细分提交。两组均通过 Metal GPUStartTime 与 GPUEndTime 计时，采集本身可能影响调度。原始数据保存在项目的 .dev/results/gpu/ 目录。</footer></main></html>"""
(out / "report.html").write_text(html, encoding="utf-8")
