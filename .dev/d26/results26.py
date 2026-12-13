import csv
import json
from pathlib import Path
from statistics import mean

from bench_resources import coverage

d = Path(__file__).resolve().parents[1]
out = d / "results/d26"
name = "M1-Max-oMLX-D26"


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def suite(tag):
    rows = read(out / (tag + ".jsonl"))
    refs = {
        r["profile"]: r["ids"]
        for r in read(d / "results/d25/verify.jsonl")
        if r["mode"] == "boost" and r["prompt_tokens"] == 8192 and not r["warm"]
    }
    assert len(rows) == (10 if tag == "pair" else 5)
    for i, r in enumerate(rows, 1):
        m = r["metrics"]
        assert (
            r["serial"] == i
            and r["cached_tokens"] == 0
            and r["hits"] == 22
            and r["chunks"] == [8191]
        )
        assert len(r["ids"]) == r["completion_tokens"] == (32 if r["warm"] else 128)
        if not r["warm"]:
            assert refs[r["profile"]] == r["ids"]
        if r["mode"] != "boost":
            assert r["split"]["hits"] > 0 and not r["split"]["delta"]
            assert bool(r["split"]["checked"]) == r["warm"]
        for field, end in [("gpu_ms", "end"), ("gpu_prefill_ms", "first")]:
            assert m[field] == coverage(r["gpu"], r["start"], r[end]) > 0
        assert (
            m["disk_read"] >= 0
            and m["disk_write"] >= 0
            and m["footprint_peak"]
            and m["samples"] > 2
        )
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
            checked=r["split"].get("checked", 0),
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
        assert len(group) == 2
        a, b, c, w, t, g, dg, io, wr = [
            mean(r[k] for r in group)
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
    data = list(suite("pair")) + list(suite("steady")) + list(suite("repeat"))
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    checks = json.loads((out / "check.json").read_text())
    assert len(checks) == 20 and all(r["delta"] == 0 for r in checks)
    replay = read(out / "replay.jsonl")
    assert len(replay) == 3 and all(
        not v["mismatch"] for r in replay for v in r["stats"].values()
    )
    text = tables(data)
    (out / "tables.md").write_text(text + "\n")
    print(text)
    print(
        "checked",
        sum(r["checked"] for r in data),
        "synthetic",
        sum(r["checked"] for r in checks),
        "timed",
        sum(not r["warm"] for r in data),
    )


if __name__ == "__main__":
    report()
