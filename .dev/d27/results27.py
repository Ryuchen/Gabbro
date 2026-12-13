import csv
import json
from pathlib import Path
from statistics import mean, median

from bench_resources import coverage

d = Path(__file__).resolve().parents[1]
out = d / "results/d27"
name = "M1-Max-oMLX-D27"


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def suite(tag):
    rows = read(out / (tag + ".jsonl"))
    refs = {
        r["profile"]: r["ids"]
        for r in read(d / "results/d25/verify.jsonl")
        if r["mode"] == "boost" and r["prompt_tokens"] == 8192 and not r["warm"]
    }
    short = {
        (r["profile"], r["trial"]): r["ids"]
        for r in read(d / "results/d19/serial.jsonl")
        if r["prompt_tokens"] == 512
    }
    assert (
        len(rows)
        == {"short": 21, "confirm": 14, "steady": 5, "long": 10, "stress": 5}[tag]
    )
    for i, r in enumerate(rows, 1):
        m = r["metrics"]
        n = r["prompt_tokens"]
        assert (
            r["serial"] == i
            and r["cached_tokens"] == 0
            and r["hits"] == (22 if n == 8192 else 0)
            and r["chunks"] == [n - 1]
        )
        assert len(r["ids"]) == r["completion_tokens"] == (32 if r["warm"] else 128)
        if not r["warm"]:
            assert (
                refs[r["profile"]] if n == 8192 else short[r["profile"], r["trial"]]
            ) == r["ids"]
        assert bool(r["kernels"]) == (r["mode"] != "base")
        if r["mode"] in ("both", "refresh"):
            for rows_count in (3, 4):
                assert r["kernels"].get(f"head{rows_count}", 0) * 40 == r[
                    "kernels"
                ].get(f"moe{rows_count}", 0)
        if tag == "steady":
            assert r["split"]["hits"] > 0
        if tag == "stress" and not r["warm"]:
            assert {
                t["d"]: t["ms"] for t in r["events"] if t["ms"] != t["actual_ms"]
            } == {1: 38.326, 2: 48.542}
        assert all(0 <= t["a"] <= t["d"] for t in r["events"])
        for field, end in [("gpu_ms", "end"), ("gpu_prefill_ms", "first")]:
            assert m[field] == coverage(r["gpu"], r["start"], r[end]) > 0
        assert (
            m["disk_read"] >= 0
            and m["disk_write"] >= 0
            and m["footprint_peak"]
            and m["samples"] > 2
        )
        cursor = r["first"]
        gaps = []
        for start, end in r["gpu"]:
            if start > cursor:
                gaps.append(1000 * (start - cursor))
            cursor = max(cursor, end)
        gaps.append(1000 * max(0, r["end"] - cursor))
        uncovered = 1000 * (r["end"] - r["first"]) - (m["gpu_ms"] - m["gpu_prefill_ms"])
        assert abs(sum(gaps) - uncovered) < 0.001
        yield dict(
            suite=tag,
            **{
                k: r[k]
                for k in (
                    "serial",
                    "profile",
                    "trial",
                    "mode",
                    "warm",
                    "prompt_tokens",
                    "completion_tokens",
                    "ttft_ms",
                    "processing_tps",
                    "gen_tps",
                    "e2e_latency_s",
                    "peak_memory_bytes",
                    "hits",
                    "depths",
                )
            },
            calls=r["split"].get("hits", 0),
            kernel_calls=r["kernels"],
            refresh=sorted({d for i in r["events"] for d in i["refresh"]}),
            draft_count=sum(t["d"] for t in r["events"]) if r["events"] else None,
            accepted=sum(t["a"] for t in r["events"]) if r["events"] else None,
            decode_seconds=r["e2e_latency_s"] - r["ttft_ms"] / 1000,
            decode_uncovered_ms=uncovered,
            largest_gap_ms=max(gaps),
            gaps_over_5ms=sum(v for v in gaps if v > 5),
            cpu_s=m["user_s"] + m["sys_s"],
            decode_gpu_ms=m["gpu_ms"] - m["gpu_prefill_ms"],
            **m,
        )


def tables(data):
    lines = [
        "| 轮次 | 语料 | 路径 | 首 token 秒 | 预填 tok/s | 生成 tok/s | 总耗时秒 | CPU 秒 | Metal 秒 | 生成 Metal 秒 | 物理峰值 GiB | 读取 MiB | 写入 MiB |",
        "|---|---|---|" + "---:|" * 10,
    ]
    for tag, prof, mode in dict.fromkeys(
        (r["suite"], r["profile"], r["mode"]) for r in data if not r["warm"]
    ):
        group = [
            r
            for r in data
            if (r["suite"], r["profile"], r["mode"]) == (tag, prof, mode)
            and not r["warm"]
        ]
        assert len(group) == (3 if tag in ("short", "confirm") else 2)
        a, b, c, w, t, g, dg, io, wr = [
            (median if len(group) == 3 else mean)(r[k] for r in group)
            for k in (
                "ttft_ms",
                "processing_tps",
                "gen_tps",
                "e2e_latency_s",
                "cpu_s",
                "gpu_ms",
                "decode_gpu_ms",
                "disk_read",
                "disk_write",
            )
        ]
        peak = max(r["footprint_peak"] for r in group)
        lines.append(
            f"| {tag} | {prof} | {mode} | {a / 1000:.3f} | {b:.1f} | {c:.2f} | {w:.3f} | {t:.2f} | {g / 1000:.3f} | {dg / 1000:.3f} | {peak / 2**30:.2f} | {io / 2**20:.2f} | {wr / 2**20:.2f} |"
        )
    return "\n".join(lines)


def report():
    data = [
        r
        for tag in ("short", "long", "steady", "confirm", "stress")
        for r in suite(tag)
    ]
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    sweep = read(out / "sweep.jsonl")
    assert len(sweep) == 6
    micro = []
    for group in sweep:
        for mode, stat in group["stats"].items():
            assert stat["delta"] == 0 and len(stat["metrics"]) == 11
            n = group["count"]
            stats = stat["metrics"]
            metal = median(s["metal_us"] for s in stats)
            micro.append(
                dict(
                    target=group["target"],
                    rows=group["rows"],
                    mode=mode,
                    elements=stat["size"],
                    median_us=median(s["us"] for s in stats),
                    metal_us=metal,
                    cpu_us=median(s["user_s"] + s["sys_s"] for s in stats) * 1e6 / n,
                    footprint_peak=max(s["footprint_peak"] for s in stats),
                    disk_read=sum(s["disk_read"] for s in stats),
                    disk_write=sum(s["disk_write"] for s in stats),
                    logical_GBs=248320 * (1536 + 128) / metal / 1000
                    if group["target"] == "head"
                    else None,
                )
            )
    with (out / "kernel.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=micro[0].keys())
        writer.writeheader()
        writer.writerows(micro)
    text = tables(data)
    (out / "tables.md").write_text(text + "\n")
    print(text)
    print(
        "timed",
        sum(not r["warm"] for r in data),
        "refresh",
        [(r["suite"], r["serial"], r["refresh"]) for r in data if r["refresh"]],
    )


if __name__ == "__main__":
    report()
