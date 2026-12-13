"""Generate performance and resource tables from validated request records."""

from statistics import mean

from check24 import validate
from stats24 import out

data = validate()
labels = {"base": "现有预取", "pending": "按需提交", "hot": "按需提交＋热点"}
ps = {"novel_en": "英文", "code_python": "Python"}


def select(tag="resident", phase="repeat", mode=None, p=None):
    return [
        s
        for s in data
        if s["suite"] == tag
        and s["phase"] == phase
        and (not mode or s["mode"] == mode)
        and (not p or s["profile"] == p)
    ]


def avg(g, key):
    return mean(r[key] for r in g)


def pair(g):
    return [
        avg(g, k)
        for k in (
            "ttft_ms",
            "processing_tps",
            "gen_tps",
            "cpu_s",
            "gpu_prefill_ms",
            "ple_exposed_ms",
        )
    ]


lines = [
    "## 预热后交错对照",
    "",
    "表内每行取同一进程 4 次重复请求的算术平均，英文和 Python 各两次。服务原有的下一块预取始终开启。热点组为 64 位行号的首版缓存。",
    "",
    "| 方案 | 首 token 秒 | 预填 tok/s | 生成 tok/s | CPU 秒 | 首 token 前 Metal 秒 | PLE 未重叠毫秒 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for mode, label in labels.items():
    g = select(mode=mode)
    a, b, c, e, f, h = pair(g)
    lines.append(
        f"| {label} | {a / 1000:.3f} | {b:.1f} | {c:.1f} | {e:.2f} | {f / 1000:.3f} | {h:.1f} |"
    )
lines += [
    "",
    "| 方案 | 进程物理占用峰值 GiB | RSS 峰值 GiB | MLX 峰值 GiB | 读盘 MiB/次 | 写盘 MiB/次 | 批量读取计划 MiB/次 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for mode, label in labels.items():
    g = select(mode=mode)
    vals = [
        max(x[k] for x in g) / 2**30
        for k in ("footprint_peak", "rss_peak", "peak_memory_bytes")
    ] + [avg(g, k) / 2**20 for k in ("disk_read", "disk_write", "planned_bytes")]
    lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
lines += [
    "",
    "峰值取该组四次中的最大值。三个内存指标有重叠，不可相加。基线和按需组停用行复用时仍保留同进程已分配的缓存，不能用峰值之差估算行缓存的成本。进程读盘包含模型其他访问。计划量按批量 pread 请求的区间长度求和，不等于磁盘实读。",
    "",
    "| 提示 | 方案 | 两次首 token 秒 | 平均预填 tok/s | 平均生成 tok/s | 两次进程读盘 MiB |",
    "|---|---|---:|---:|---:|---:|",
]
for p, title in ps.items():
    for m, label in labels.items():
        g = select(mode=m, p=p)
        a, b, c, *_ = pair(g)
        tt = " / ".join(f"{r['ttft_ms'] / 1000:.3f}" for r in g)
        io = " / ".join(f"{r['disk_read'] / 2**20:.2f}" for r in g)
        lines.append(f"| {title} | {label} | {tt} | {b:.1f} | {c:.1f} | {io} |")
for mode in ("pending", "hot"):
    pairs = list(
        zip(
            *([x["ttft_ms"] for x in select(mode=m)] for m in ["base", mode]),
            strict=True,
        )
    )
    a, b = map(mean, zip(*pairs, strict=True))
    print(
        mode,
        "mean diff ms",
        a - b,
        "percent",
        100 * (1 - b / a),
        "wins",
        sum(x > y for x, y in pairs),
        "raw diffs",
        [round(x - y, 1) for x, y in pairs],
    )
lines += [
    "",
    "## 缓存填充与索引宽度",
    "",
    "两种提示按英文、Python 顺序填充。64 位版另有交错对照。32 位版在独立进程中按相同顺序再跑一次英文和 Python。独立进程间的时间差仅供观察，不能归因于行号宽度。",
    "",
    "| 行号 | 阶段 | 提示 | 命中率 | 需底层读取的不同行 | 淘汰行 | 保留 MiB | 组装毫秒 | 读盘 MiB | 首 token 秒 |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for tag in ("resident", "compact"):
    for phase in ("first", "repeat"):
        for r in select(tag, phase, "hot"):
            lines.append(
                f"""| {64 if tag == "resident" else 32} 位 | {"填充" if phase == "first" else "重复"} | {ps[r["profile"]]} | {r["hit_pct"]:.2f}% | {r["distinct_reads"]:,} | {r["evicted"]:,} | {r["retained_bytes"] / 2**20:.2f} | {r["assemble_ms"]:.1f} | {r["disk_read"] / 2**20:.2f} | {r["ttft_ms"] / 1000:.3f} |"""
            )
lines += [
    "",
    "| 紧凑版阶段 | 提示 | 预填 tok/s | 生成 tok/s | CPU 秒 | 首 token 前 Metal 秒 | 进程物理峰值 GiB | MLX 峰值 GiB |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for phase in ("first", "repeat"):
    for x in select("compact", phase):
        lines.append(
            f"""| {"填充" if phase == "first" else "重复"} | {ps[x["profile"]]} | {x["processing_tps"]:.1f} | {x["gen_tps"]:.1f} | {x["cpu_s"]:.2f} | {x["gpu_prefill_ms"] / 1000:.3f} | {x["footprint_peak"] / 2**30:.3f} | {x["peak_memory_bytes"] / 2**30:.3f} |"""
        )
(out / "tables.md").write_text("\n".join(lines) + "\n")
