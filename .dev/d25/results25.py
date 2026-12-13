"""Reproduce the latency and throughput comparison from raw per-request traces."""

import csv
import json
from pathlib import Path
from statistics import mean, median

from bench_resources import coverage

d = Path(__file__).resolve().parents[1]
out = d / "results/d25"
name = "M1-Max-oMLX-D25"


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def verify(tag, complete=True):
    rows = read(out / (tag + ".jsonl"))
    refs = {
        (r["profile"], r["trial"]): r["ids"]
        for r in read(d / "results/d19/serial.jsonl")
        if r["prompt_tokens"] == 512
    }
    for r in rows:
        k = r["profile"], r["trial"]
        n = r["prompt_tokens"]
        if not r["warm"] and (n == 8192 or tag == "holdout") and r["mode"] == "base":
            refs[n, k] = r["ids"]
    if complete:
        assert len(rows) == {"run": 35, "verify": 24, "holdout": 18}[tag]
    result = []
    for i, r in enumerate(rows, 1):
        m = r["metrics"]
        assert i == r["serial"] and r["cached_tokens"] == 0
        n = r["prompt_tokens"]
        assert r["chunks"] == [n - 1]
        assert len(r["ids"]) == r["completion_tokens"] == (32 if r["warm"] else 128)
        assert bool(r["hits"]) == (r["mode"] != "base" and n == 8192)
        assert r["depths"]
        for field, stop in [("gpu_ms", "end"), ("gpu_prefill_ms", "first")]:
            assert m[field] == coverage(r["gpu"], r["start"], r[stop]) and m[field] > 0
        assert (
            m["disk_read"] >= 0
            and m["disk_write"] >= 0
            and m["samples"] >= 2
            and m["rss_peak"]
            and m["footprint_peak"]
        )
        k = r["profile"], r["trial"]
        pos = None
        if not r["warm"]:
            ref = refs.get(k if n == 512 and tag != "holdout" else (n, k))
            if ref is None and not complete:
                continue
            pos = next(
                (
                    j + 1
                    for j, (x, y) in enumerate(zip(ref, r["ids"], strict=True))
                    if x != y
                ),
                None,
            )
            if pos is not None:
                print("DIFF", tag, i, r["mode"], pos)
        result.append(
            dict(
                suite=tag,
                **{
                    k: r[k]
                    for k in (
                        "serial",
                        "warm",
                        "mode",
                        "profile",
                        "trial",
                        "prompt_tokens",
                        "completion_tokens",
                        "ttft_ms",
                        "processing_tps",
                        "gen_tps",
                        "e2e_latency_s",
                        "peak_memory_bytes",
                        "hits",
                    )
                },
                first_diff=pos,
                deferred=r.get("deferred", 0),
                cpu_s=m["user_s"] + m["sys_s"],
                **m,
            )
        )
    return result


def tables(data):
    lines = []
    for tag, title in [
        ("run", "首轮筛选"),
        ("verify", "延后探测复测"),
        ("holdout", "短代码追加复测"),
    ]:
        lines += [
            "### " + title,
            "",
            "| 输入 | 策略 | 次数 | 首 token 秒 | 预填 tok/s | 生成 tok/s | CPU 秒 | Metal 秒 | 物理峰值 GiB | 读盘 MiB | 写盘 MiB | 全程秒 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for size in (512, 8192):
            for p in ("code_python", "novel_en", "code_mixed"):
                for mode in ("base", "fixed", "paired", "boost"):
                    group = [
                        r
                        for r in data
                        if not r["warm"]
                        and r["suite"] == tag
                        and r["mode"] == mode
                        and r["prompt_tokens"] == size
                        and r["profile"] == p
                    ]
                    if not group:
                        continue
                    a, b, c, t, g, io, writes, wall = [
                        (median if size == 512 else mean)(r[k] for r in group)
                        for k in (
                            "ttft_ms",
                            "processing_tps",
                            "gen_tps",
                            "cpu_s",
                            "gpu_ms",
                            "disk_read",
                            "disk_write",
                            "e2e_latency_s",
                        )
                    ]
                    peak = max(r["footprint_peak"] for r in group)
                    label = {
                        "code_python": "Python",
                        "code_mixed": "混合代码",
                        "novel_en": "英文",
                    }[p]
                    lines.append(
                        f"| {label} {size} | {mode} | {len(group)} | {a / 1000:.3f} | {b:.1f} | {c:.2f} | {t:.2f} | {g / 1000:.2f} | {peak / 2**30:.2f} | {io / 2**20:.2f} | {writes / 2**20:.2f} | {wall:.3f} |"
                    )
        lines.append("")
    return "\n".join(lines)


def report():
    data = verify("run") + verify("verify") + verify("holdout")
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    text = tables(data)
    (out / "tables.md").write_text(text)
    print(text)
    print(
        "measured",
        sum(not r["warm"] for r in data),
        "diffs",
        sum(bool(r["first_diff"]) for r in data),
    )


if __name__ == "__main__":
    report()
