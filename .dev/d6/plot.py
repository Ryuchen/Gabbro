import csv
from pathlib import Path
from statistics import median

root = Path(".dev/results/d6")
data = list(csv.DictReader((root / "cpu.csv").open()))
g = [x for x in data if x["serial"] == "18"]
assert len(g) == 220
ctrl = [
    median(
        float(x["ms"])
        for x in data
        if x["serial"] not in ["18", "11"]
        and x["profile"] == z["profile"]
        and x["cycle"] == z["cycle"]
    )
    for z in g
]
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="708" viewBox="0 0 1180 708" role="img"><title>M1 Max 单请求 Decode 慢周期时间线</title><rect width="1180" height="708" fill="#fafbfc"/><g font-family="PingFang SC,system-ui,sans-serif" fill="#152843">'
]
a = s.append


def label(x, y, t, size=15, color="#152843", align="start", bold=400):
    a(
        f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{bold}">{t}</text>'
    )


def line(x, y, r, b, stroke, w=1):
    a(
        f'<line x1="{x}" y1="{y}" x2="{r}" y2="{b}" stroke="{stroke}" stroke-width="{w}"/>'
    )


label(52, 54, "M1 Max  /  单请求 Decode 的一次连续掉速", 28, bold=650)
label(
    52,
    88,
    "Python 续写 · 384 tokens · 固定 MTP 深度 1 · 第 7 轮 · 58.3 tok/s",
    17,
    "#52657c",
)
x = lambda i: 93 + 4.62 * i
for i, (k, t, col) in enumerate(
    [
        ("gpu", "Metal 执行区间", "#15658c"),
        ("queued", "已提交，待执行", "#ec9038"),
        ("empty", "暂无已提交工作", "#b74e68"),
        ("ctrl", "其余 8 轮同位置中位数", "#26354d"),
    ]
):
    left = 52 + i * 231
    line(left, 127, left + 24, 127, col, 5 if i != 3 else 2)
    label(left + 33, 132, t)
for i in [0, 20, 40, 60, 80, 100]:
    y = 446 - i * 2.85
    line(88, y, 1112, y, "#d7e0e9")
    label(77, y + 5, str(i), 14, align="end")
label(47, 150, "ms", 13)
for i, row in enumerate(g):
    y = 446
    for k, col in [("gpu", "#15658c"), ("queued", "#ec9038"), ("empty", "#b74e68")]:
        yy = y - float(row[k]) * 2.85
        line(x(i), y, x(i), yy, col, 4.2)
        y = yy


def curve(seq, base, scale, color, width):
    pts = " ".join(f"{x(i):.1f},{base - z * scale:.1f}" for i, z in enumerate(seq))
    a(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="{width}"/>')


curve(ctrl, 446, 2.85, "#26354d", 1.9)
label(1115, 182, "第 144–180 周期内", 16, align="end", bold=600)
label(1115, 208, "31 次超过 40 ms", 16, align="end")
label(93, 490, "推理进程在性能核上的 CPU 用时占比", 16, "#674d9a", bold=600)
label(475, 490, "GPU 处于 P6 的时间占比（约 100 ms 采样）", 16, "#007a61", bold=600)
for i in [0, 50, 100]:
    y = 614 - i * 1.03
    line(88, y, 1112, y, "#d7e0e9")
    label(77, y + 5, str(i) + "%", 14, align="end")
for k, c in [("big", "#674d9a"), ("p6", "#007a61")]:
    curve([float(r[k]) for r in g], 614, 1.03, c, 2)
for i in [1, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220]:
    label(x(i - 1), 640, i, 14, align="middle")
label(1110, 665, "MTP 验证周期序号", 14, align="end")
label(
    53,
    683,
    "横轴按周期等距排列。Metal 时间按本进程命令缓冲区的执行区间取并集，包含可能的抢占时间。",
    14,
    "#536782",
)
a("</g></svg>")
(root / "trace.svg").write_text("".join(s))
import xml.etree.ElementTree as ET

ET.parse(root / "trace.svg")
