"""Recompute all summary numbers from per-request traces, without MLX."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d28"))
from gaps28 import gaps  # noqa: E402

counts = {"screen": 9, "confirm": 24, "long": 8, "isolate": 12, "repeat": 12, "rec": 4}

d = Path(__file__).resolve().parents[1]
out = d / "results/d29"
name = "M1-Max-oMLX-D29"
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
    for tag, expected in counts.items():
        data = read(f"d29/{tag}.jsonl")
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
            assert r["tile"] == 72
            if variant == "rec":
                assert r["rec_hits"] and set(r["rec_hits"]) == {8191}
            gdn = r.get("gdn_hits", [0, 0])
            assert min(gdn) > 0 if variant in ("both", "gdn") else max(gdn) == 0
            m = r["metrics"]
            rows.append(
                dict(
                    tag=tag,
                    rec_calls=len(r.get("rec_hits", [])),
                    partial_steps=r["partial_steps"],
                    prework_calls=gdn[0],
                    norm_calls=gdn[1],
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


def micro():
    data = []
    table = []

    def add(tag, n, k, rs):
        for j, r in enumerate(rs):
            div = 160 if tag in ("pair", "replay") else 1
            data.append(
                dict(
                    stage=tag,
                    width=n,
                    variant=k,
                    rep=j + 1,
                    units_per_batch=div,
                    us_per_unit=r["us"] if div > 1 else 1000 * r["ms"],
                    metal_us_per_unit=r["metal_ms"] * 1000 / div,
                    cpu_s=r["user_s"] + r["sys_s"],
                    footprint_bytes=r["footprint_peak"],
                    read_bytes=r["disk_read"],
                    write_bytes=r["disk_write"],
                )
            )

    for tag in ("replay", "pair"):
        for r in read("d29/" + tag + ".jsonl"):
            for k, st in r["stats"].items():
                assert not st["mismatch"] and len(st["measurements"]) == 9
                add(tag, r["rows"], k, st["measurements"])
    for r in read("d29/gdn.jsonl"):
        for k, rs in r["stats"].items():
            add(("prework", "norm")[r["i"]], r["m"], k, rs)
    for r in read("d29/recurrent.jsonl"):
        for k, st in r["stats"].items():
            if st["delta"]:
                continue
            add("recurrence", r["m"], k, st["measurements"])
    for r in read("d29/pipeline.jsonl"):
        for k, st in r["stats"].items():
            assert st["delta"] == 0 and len(st["measurements"]) == 7
            add("pipeline", r["m"], k, st["measurements"])
    write("kernel.csv", data)
    for tag in ("prework", "norm", "recurrence", "pipeline"):
        for n in (511, 8191):
            t = [r for r in data if r["stage"] == tag and r["width"] == n]
            times = {
                k: median(r["metal_us_per_unit"] for r in t if r["variant"] == k) / 1000
                for k in sorted({r["variant"] for r in t})
            }
            a = {"recurrence": "4x2", "pipeline": "12x16"}.get(tag, "base")
            b = {
                "prework": "r8",
                "norm": "h16",
                "pipeline": "8x16",
                "recurrence": min((k for k in times if k != a), key=times.get),
            }[tag]
            table.append(
                f"| {tag} | {n} | {a} | {b} | {times[a]:.3f} | {times[b]:.3f} | {(1 - times[b] / times[a]) * 100:+.1f}% |"
            )
    return "\n".join(table)


def report():
    rows = collect()
    groups = []
    for tag in counts:
        for p in profiles:
            for v in ("base", "short", "hold", "both", "stable", "gdn", "rec"):
                rs = [
                    r
                    for r in rows
                    if (r["tag"], r["profile"], r["variant"]) == (tag, p, v)
                ]
                if not rs:
                    continue
                fn = mean if rs[0]["tokens"] == 8192 else median
                vals = " | ".join(
                    f"{fn(r[k] for r in rs):.2f}"
                    for k in [
                        "ttft_ms",
                        "prefill",
                        "decode",
                        "total_s",
                        "cpu_s",
                        "gpu_ms",
                        "uncovered_ms",
                        "footprint_GiB",
                        "read_MiB",
                        "write_MiB",
                    ]
                )
                groups.append(f"| {tag} | {labels[p]} | {v} | {len(rs)} | {vals} |")
    route = []
    for r in read("d29/routes.jsonl"):
        m = r["m"]
        n = len(r["route"])
        assert n % 40 == 0
        route.append(
            f"| {labels[r['profile']]} | {m} | {n} | {r['matches'] / (8 * n * (m - 1)) * 100:.1f}% | {100 * r['fixed'] / r['matches']:.1f}% | {100 * r['repeats'] / r['total']:.1f}% |"
        )
    comparisons = []
    for tag in ("confirm", "repeat", "isolate", "long", "rec"):
        for profile in profiles:
            rs = [r for r in rows if r["tag"] == tag and r["profile"] == profile]
            for i in range(0, len(rs), 2):
                first, second = rs[i : i + 2]
                old, new = (
                    (first, second) if first["variant"] == "base" else (second, first)
                )
                assert (
                    old["trial"] == new["trial"]
                    and old["variant"] == "base"
                    and new["variant"] != "base"
                )
                comparisons.append(
                    f"| {tag} | {labels[profile]} | {old['trial']} | {old['serial']} / {new['serial']} | {old['decode']:.1f} | {new['decode']:.1f} | {new['decode'] - old['decode']:+.1f} | {old['ttft_ms'] - new['ttft_ms']:+.1f} | {(old['total_s'] - new['total_s']) * 1000:+.0f} |"
                )
    orig = [r for r in rows if r["tag"] == "rec" and r["variant"] == "base"]
    candidate = [r for r in rows if r["tag"] == "rec" and r["variant"] == "rec"]

    def avg(rs, k):
        return mean(r[k] for r in rs)

    if candidate:
        assert all(r["rec_calls"] == 30 for r in candidate)
        desc = (
            f"rec 轮在同一段 8K 英文输入上只改流水线块长。两次候选请求均命中 30 次。首 token 均值从 {avg(orig, 'ttft_ms') / 1000:.3f} 秒变为 {avg(candidate, 'ttft_ms') / 1000:.3f} 秒。"
            f"预填从 {avg(orig, 'prefill'):.2f} 变为 {avg(candidate, 'prefill'):.2f} tok/s。首 token 前的 Metal 覆盖时间由 {avg(orig, 'gpu_prefill_ms'):.0f} 变为 {avg(candidate, 'gpu_prefill_ms'):.0f} ms。这项改动只保留在实验脚本中。"
        )
    else:
        desc = ""
    template = (d / "d29/summary.md").read_text()
    for k, v in dict(
        rec_summary=desc,
        comparisons="\n".join(comparisons),
        main="\n".join(groups),
        routes="\n".join(route),
        kernel=micro(),
        requests=str(len(rows)),
        tokens=str(len(rows) * 128),
    ).items():
        template = template.replace("{{" + k + "}}", v)
    (out / (name + ".md")).write_text(template)
    print(*groups, sep="\n")


if __name__ == "__main__":
    report()
