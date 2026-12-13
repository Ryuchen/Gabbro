"""Recompute paired results from the private D31 traces."""

import csv
import json
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import mean, median

d = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(d / "d28"))
gaps = import_module("gaps28").gaps
out = d / "results/d31"
name = "M1-Max-oMLX-D31"
expected = {
    "dynamic": 16,
    "reuse": 16,
    "cost": 24,
    "fresh": 24,
    "confirm": 32,
    "long": 12,
}


def read(p):
    return [json.loads(s) for s in (d / "results" / p).read_text().splitlines()]


def write(file, rows):
    with (out / file).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(tags):
    rows = []
    refs = {}
    for path in ["d19/serial", "d25/verify", "d25/holdout", "d30/repeat"]:
        for r in read(path + ".jsonl"):
            n = r["prompt_tokens"]
            if (
                (n == 512 and path == "d19/serial")
                or (
                    path in ("d25/holdout", "d30/repeat")
                    and n == 512
                    and not r["warm"]
                    and r["mode"] == "base"
                )
                or (n == 8192 and r.get("mode") == "boost" and not r["warm"])
            ):
                key = (n, r["profile"], r["trial"])
                assert refs.setdefault(key, r["ids"]) == r["ids"]
    hashes = {}
    for tag in tags:
        data = [r for r in read("d31/" + tag + ".jsonl") if not r["warm"]]
        assert len(data) == expected[tag]
        for r in data:
            if r["mode"] == "base":
                key = (r["prompt_tokens"], r["profile"], r["trial"])
                assert refs.setdefault(key, r["ids"]) == r["ids"]
                assert hashes.setdefault(key, r["prompt_sha"]) == r["prompt_sha"]
        for r in data:
            n, p, j = r["prompt_tokens"], r["profile"], r["trial"]
            key = (n, p, j)
            assert hashes[key] == r["prompt_sha"] and r["ids"] == refs[key]
            assert len(r["ids"]) == r["completion_tokens"] and r["divergence"] is None
            assert not r["cached_tokens"] and r["hits"] == (22 if n == 8192 else 0)
            variant = r["mode"]
            hs = r["head_stats"]
            calls = hs.get("calls", 0)
            gh = sum(r.get("gemm_hits", {}).values())
            assert gh == (80 if variant in ("gemm", "all") else 0)
            assert calls == sum(hs.get(str(i), 0) for i in [32768, 65536, 81920, 98304])
            m = r["metrics"]
            rows.append(
                dict(
                    tag=tag,
                    profile=p,
                    trial=j,
                    variant=variant,
                    serial=r["serial"],
                    sha256=r["prompt_sha"],
                    tokens=n,
                    completion=r["completion_tokens"],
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
                    partial_calls=calls,
                    rebuilds=hs.get("builds", 0),
                    extra=hs.get("extra", 0),
                    fallback=hs.get("fallback")
                    if variant in ("dynamic", "reuse", "combo", "all")
                    else None,
                    gemm_calls=gh,
                    accepted=r["accepted"],
                    proposed=r["proposed"],
                    head=json.dumps(hs),
                    **gaps(r),
                )
            )
    assert len(set(hashes.values())) == len(hashes)
    return rows


def compare(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = r["tag"] if r["tag"] != "long" else "8K " + r["profile"]
        groups[k][r["variant"]].append(r)
    results = []
    pairs = []
    for group, variants in groups.items():
        base = variants["base"]
        for v in ("base", "dynamic", "reuse", "cost", "combo", "gemm", "all"):
            if v not in variants:
                continue
            rs = variants[v]
            assert len(rs) == len(base)
            fn = mean if group.startswith("8K") else median
            gains = []
            for a, b in zip(base, rs):
                assert a["sha256"] == b["sha256"]
                delta = (b["decode"] / a["decode"] - 1) * 100
                gains.append(delta)
                if v != "base":
                    pairs.append(
                        f"| {group} | {a['profile']} | {a['trial']} | {v} | {a['serial']}/{b['serial']} | {a['decode']:.1f} | {b['decode']:.1f} | {delta:+.2f}% | {a['ttft_ms'] - b['ttft_ms']:+.1f} | {(a['total_s'] - b['total_s']) * 1000:+.0f} |"
                    )
            vals = " | ".join(
                f"{fn(r[key] for r in rs):.3f}"
                for key in (
                    "prefill",
                    "ttft_ms",
                    "decode",
                    "total_s",
                    "cpu_s",
                    "gpu_prefill_ms",
                    "gpu_decode_ms",
                    "footprint_GiB",
                    "read_MiB",
                    "write_MiB",
                )
            )
            change = (
                f"{sum(g > 0 for g in gains)}/{len(gains)} | {median(gains):+.2f}%"
                if v != "base"
                else "— | —"
            )
            results.append(
                f"| {group} | {v} | {len(rs)} | {change} | {sum(r['partial_calls'] for r in rs)} | {sum(r['rebuilds'] for r in rs)} | {vals} |"
            )
    return "\n".join(results), "\n".join(pairs)


def micro():
    data = []
    groups = []
    for r in read("d31/replay.jsonl"):
        assert r["layers"] == [0, 13, 26, 39] and r["exact"] and r["routes"] == 65528
        for v, rs in r["stats"].items():
            assert len(rs) == 5
            seq = []
            for j, m in enumerate(rs):
                row = dict(
                    k=r["k"],
                    variant=v,
                    rep=j + 1,
                    projections=4,
                    ms=m["ms"] / 4,
                    metal_ms=m["metal_ms"] / 4,
                    cpu_ms=1000 * (m["user_s"] + m["sys_s"]) / 4,
                    footprint_GiB=m["footprint_peak"] / 2**30,
                    read_MiB=m["disk_read"] / 2**20,
                    write_MiB=m["disk_write"] / 2**20,
                )
                seq.append(row)
                data.append(row)
            values = " | ".join(
                f"{median(m[k] for m in seq):.3f}"
                for k in (
                    "ms",
                    "metal_ms",
                    "cpu_ms",
                    "footprint_GiB",
                    "read_MiB",
                    "write_MiB",
                )
            )
            groups.append(f"| {r['k']} | {v} | {values} |")
    assert len(data) == 70
    write("kernel.csv", data)
    return "\n".join(groups)


def breakdown(rows):
    table = []
    for code, kind in [(True, "代码"), (False, "小说")]:
        cases = [
            r
            for r in rows
            if r["tag"] == "confirm" and r["profile"].startswith("code_") == code
        ]
        base = [r for r in cases if r["variant"] == "base"]
        for mode in ("base", "combo"):
            group = [r for r in cases if r["variant"] == mode]
            assert len(group) == len(base) == 8
            heads = [json.loads(r["head"]) for r in group]
            widths = [
                sum(h.get(str(k), 0) for h in heads) for k in (65536, 81920, "fallback")
            ]
            depth = [
                sum(json.loads(r["depths"]).get(str(i), 0) for r in group)
                for i in range(4)
            ]
            gains = [(r["decode"] / a["decode"] - 1) * 100 for a, r in zip(base, group)]
            diff = median(
                (a["total_s"] - r["total_s"]) * 1000 for a, r in zip(base, group)
            )
            change = (
                f"{sum(g > 0 for g in gains)}/8 | {median(gains):+.2f}% | {diff:+.1f}"
                if mode != "base"
                else "— | — | —"
            )
            fields = " | ".join(
                f"{median(r[key] for r in group):.3f}"
                for key in (
                    "decode",
                    "total_s",
                    "cpu_s",
                    "gpu_decode_ms",
                    "footprint_GiB",
                    "read_MiB",
                    "write_MiB",
                )
            )
            w = " / ".join(map(str, widths)) if mode != "base" else "—"
            ds = " / ".join(map(str, depth))
            table.append(f"| {kind} | {mode} | {change} | {fields} | {w} | {ds} |")
    return "\n".join(table)


def calibration():
    samples = defaultdict(list)
    for r in read("d30/repeat.jsonl"):
        if r["warm"] or r["mode"] != "base":
            continue
        for e in r["events"]:
            if e["timed"]:
                samples[e["d"]].append(e["ms"])
    profile = [round(median(samples[i]), 2) for i in range(4)]
    assert profile == [16.31, 22.97, 31.14, 38.02]
    return "、".join(f"{v:.2f}" for v in profile)


def warmups():
    result = []
    for r in read("d31/long.jsonl"):
        if r["warm"]:
            m = r["metrics"]
            vals = (
                r["ttft_ms"],
                r["processing_tps"],
                r["gen_tps"],
                m["user_s"] + m["sys_s"],
                m["gpu_ms"],
                m["footprint_peak"] / 2**30,
                m["disk_read"] / 2**20,
                m["disk_write"] / 2**20,
            )
            result.append(
                f"| {r['profile']} | " + " | ".join(f"{n:.2f}" for n in vals) + " |"
            )
    assert len(result) == 2
    return "\n".join(result)


def report():
    rows = collect(expected)
    write(name + ".csv", rows)
    main, pairs = compare(rows)
    texts = [
        [r["actual"] for r in json.loads((out / f"http-{v}.json").read_text())]
        for v in ("base", "all")
    ]
    assert len(texts[0]) == 4 and texts[0] == texts[1]
    template = (d / "d31/summary.md").read_text()
    for k, v in dict(
        main=main,
        breakdown=breakdown(rows),
        calibration=calibration(),
        warmups=warmups(),
        pairs=pairs,
        kernel=micro(),
        tokens=str(sum(r["completion"] for r in rows)),
        requests=str(len(rows)),
    ).items():
        template = template.replace("{{" + k + "}}", v)
    assert "{{" not in template
    (out / (name + ".md")).write_text(template)
    print(main)


if __name__ == "__main__":
    report()
