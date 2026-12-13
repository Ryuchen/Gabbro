"""Append the generated paired-replay tables to the local Chinese report."""

from statistics import mean, median

from check23 import name, out, profiles, rows

data = rows("moe")
labels = dict(novel_en="英文", code_python="Python")
lines = [
    "## 真实输入回放",
    "",
    "从两条请求分别取第 1、2、11、12、23、24、39、40 次 QSA 调用。对相同的 Q、K、V 和选择结果先核对输出字节，再交替执行 4 对。每个调用各取中位数，按样本求和。下表只代表这 8 次抽样，不含索引生成、模型其他部分和网络开销。",
    "",
    "| 输入 | 原路径 ms | 直读 ms | 耗时降低 | 直读更快的调用数 |",
    "|---|---:|---:|---:|---:|",
]
for p in profiles:
    (row,) = [r for r in data if r.get("mode") == "audit_moe" and r["profile"] == p]
    pairs = [[median(s["times"][k]) for k in ("64", "65")] for s in row["real"]]
    a, b = map(sum, zip(*pairs, strict=True))
    lines.append(
        f"| {labels[p]} | {a:.2f} | {b:.2f} | {100 * (1 - b / a):.2f}% | {sum(y < x for x, y in pairs)}/8 |"
    )
lines += [
    "",
    "## 3-bit MoE 分块",
    "",
    "在第 0、13、26、39 层取两块预填的真实排序输入和路由，每块有 65,536 或 65,528 条路由。Gate+Up 和 Down 各有 16 个输入。每种配置先做逐字节比对，再随机交替执行 5 次。先取单个输入的中位数，再对同类输入取平均。只测投影，块元数据提前计算。每一列单位均为毫秒。",
    "",
    "| 投影 | 16×32 | 32×32（当前） | 16×64 | 32×64 | 64×64 | 64×32 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for p in profiles:
    for label in ("gate_up", "down"):
        part = [r for r in data if r.get("label") == label and r["profile"] == p]
        vals = [mean(median(r["times"][str(k)]) for r in part) for k in range(1, 7)]
        lines.append(
            f"| {labels[p]} {label} | " + " | ".join(f"{v:.2f}" for v in vals) + " |"
        )
section = "\n".join(lines)
print(section)
path = out / (name + ".md")
content = path.read_text().split("## 真实输入回放")[0].rstrip()
_, marker, after = path.read_text().partition("## 结论与复核")
path.write_text(content + "\n\n" + section + "\n\n" + marker + after)
