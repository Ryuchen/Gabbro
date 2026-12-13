"""Recompute all summary numbers from per-request traces, without MLX."""

import csv
import json
from pathlib import Path
from statistics import mean, median

from gaps28 import gaps

d = Path(__file__).resolve().parents[1]
out = d / "results/d28"
name = "M1-Max-oMLX-D28"
profiles = ["code_python", "novel_en"]
labels = {"code_python": "Python", "novel_en": "英文"}


def read(path):
    return [json.loads(s) for s in (d / "results" / path).read_text().splitlines()]


def write(file, rows):
    with (out / file).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    refs = {}
    for path in ["d19/serial.jsonl", "d25/verify.jsonl"]:
        for r in read(path):
            n = r["prompt_tokens"]
            if (n == 512 and path.startswith("d19")) or (
                n == 8192 and r.get("mode") == "boost" and not r["warm"]
            ):
                key = (n, r["profile"], r["trial"])
                assert refs.setdefault(key, r["ids"]) == r["ids"]
    rows = []
    for tag, expected in [
        ("screen", 24),
        ("confirm", 24),
        ("depth", 12),
        ("long", 8),
        ("steady", 4),
    ]:
        data = read(f"d28/{tag}.jsonl")
        assert len([r for r in data if not r["warm"]]) == expected
        for r in data:
            if r["warm"]:
                continue
            n, p, j = r["prompt_tokens"], r["profile"], r["trial"]
            assert (
                len(r["ids"]) == 128
                and r["ids"] == refs[n, p, j]
                and r["divergence"] is None
            )
            assert not r["cached_tokens"] and r["hits"] == (22 if n == 8192 else 0)
            variant = r["mode"]
            if tag == "depth":
                assert len(r["depths"]) == 1
                variant = next(iter(r["depths"]))
            if tag in ("long", "steady"):
                variant = {65: "direct", 72: "packed"}[r["tile"]]
            m = r["metrics"]
            rows.append(
                dict(
                    tag=tag,
                    variant=variant,
                    profile=p,
                    trial=j,
                    serial=r["serial"],
                    tokens=n,
                    completion=128,
                    ttft_ms=r["ttft_ms"],
                    prefill=r["processing_tps"],
                    decode=r["gen_tps"],
                    total_s=r["e2e_latency_s"],
                    cpu_s=m["user_s"] + m["sys_s"],
                    gpu_ms=m["gpu_ms"],
                    gpu_prefill_ms=m["gpu_prefill_ms"],
                    gpu_decode_ms=m["gpu_ms"] - m["gpu_prefill_ms"],
                    footprint_GiB=m["footprint_peak"] / 2**30,
                    rss_GiB=m["rss_peak"] / 2**30,
                    mlx_GiB=r["peak_memory_bytes"] / 2**30,
                    read_MiB=m["disk_read"] / 2**20,
                    write_MiB=m["disk_write"] / 2**20,
                    pageins=m["pageins"],
                    qsa_calls=r["hits"],
                    exact=True,
                    depths=json.dumps(r["depths"]),
                    **gaps(r),
                )
            )
    write(name + ".csv", rows)
    return rows


def kernels():
    rows = []
    table = []
    for group in ("qsa", "pack"):
        items = json.loads((out / (group + ".json")).read_text())
        assert len(items) == 6
        for item in items:
            n = item["n"]
            length = n + item["offset"]
            stats = item["runs"]
            for v, rs in stats.items():
                assert len(rs) == (8 if group == "qsa" else 12)
                for i, r in enumerate(rs):
                    rows.append(dict(group=group, kv=length, n=n, v=v, rep=i + 1, **r))
            if group == "pack":
                a, b = [median(r["ms"] for r in stats[k]) for k in ("65", "72")]
                table.append(
                    f"| {length} | {n} | {a:.3f} | {b:.3f} | {(1 - b / a) * 100:+.1f}% |"
                )
    write("kernel.csv", rows)
    return "\n".join(table)


def report():
    rows = collect()
    kernel = kernels()

    def pick(tag, p, v):
        return [
            r for r in rows if (r["tag"], r["profile"], r["variant"]) == (tag, p, v)
        ]

    def fmt(rs, keys, fn=median):
        return " | ".join(f"{fn(r[k] for r in rs):.2f}" for k in keys.split())

    main = []
    timings = []
    changes = []
    for tag, modes in [
        ("long", ["direct", "packed"]),
        ("steady", ["direct", "packed"]),
        ("confirm", ["normal", "medium"]),
        ("depth", list("3457")),
        ("screen", ["normal", "medium", "sparse", "first"]),
    ]:
        for p in profiles:
            if tag == "steady" and p != "novel_en":
                continue
            if tag == "depth" and p == "novel_en":
                continue
            sentences = []
            for v in modes:
                rs = pick(tag, p, v)
                agg = mean if tag in ("long", "steady") else median
                lead = f"| {tag} | {labels[p]} | {v} |"
                main.append(
                    lead
                    + f" {len(rs)} | "
                    + fmt(
                        rs,
                        "ttft_ms prefill decode total_s cpu_s gpu_ms footprint_GiB read_MiB write_MiB",
                        agg,
                    )
                    + " |"
                )
                timings.append(
                    lead
                    + " "
                    + fmt(
                        rs,
                        "cycles buffers gpu_decode_ms uncovered_ms before_commit_ms queued_ms verify_gap_ms tail_ms",
                        agg,
                    )
                    + " |"
                )
                if tag == "long":
                    sentences.append(
                        [
                            mean(r[k] for r in rs)
                            for k in [
                                "ttft_ms",
                                "prefill",
                                "decode",
                                "total_s",
                                "gpu_prefill_ms",
                            ]
                        ]
                    )
            if tag == "long":
                a, b = sentences
                pairs = [
                    x["ttft_ms"] - y["ttft_ms"]
                    for x, y in zip(pick(tag, p, "direct"), pick(tag, p, "packed"))
                ]
                changes.append(
                    f"| {labels[p]} | {a[1]:.1f} → {b[1]:.1f} | {(b[1] / a[1] - 1) * 100:+.2f}% | {a[0] - b[0]:+.0f} | {pairs[0]:+.0f} / {pairs[1]:+.0f} | {a[4] - b[4]:+.0f} | {a[2]:.2f} → {b[2]:.2f} | {(a[3] - b[3]) * 1000:+.0f} |"
                )
    ctrl = pick("steady", "novel_en", "direct")
    cand = pick("steady", "novel_en", "packed")
    assert len(ctrl) == len(cand) == 2
    assert all(
        r["cycles"] == 87 and json.loads(r["depths"]) == {"1": 87} for r in ctrl + cand
    )

    def speeds(rs):
        return "、".join(f"{r['decode']:.1f}" for r in rs)

    def avg(rs, k):
        return mean(r[k] for r in rs)

    steady = (
        f"steady 追加复测在同一段英文上把两边的草稿深度都固定为 1，预热后按 BAAB 运行。四个请求均执行了 87 轮单草稿验证。"
        f"对照生成速度为 {speeds(ctrl)} tok/s，候选为 {speeds(cand)} tok/s，"
        f"均值从 {avg(ctrl, 'decode'):.2f} 变为 {avg(cand, 'decode'):.2f} tok/s。"
        f"首 token 从 {avg(ctrl, 'ttft_ms') / 1000:.3f} 秒变为 {avg(cand, 'ttft_ms') / 1000:.3f} 秒。"
        "此轮用于隔离验证策略的影响，未合并到下表的自适应结果。"
    )
    template = (d / "d28/summary.md").read_text()
    for k, v in dict(
        main="\n".join(main),
        timings="\n".join(timings),
        steady=steady,
        changes="\n".join(changes),
        kernel=kernel,
    ).items():
        template = template.replace("{{" + k + "}}", v)
    (out / (name + ".md")).write_text(template)
    print(*changes, sep="\n")


if __name__ == "__main__":
    report()
