"""Recompute all summary numbers from per-request traces, without MLX."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d28"))
from gaps28 import gaps  # noqa: E402

counts = {"moe": 12, "head": 20, "verify": 33, "long": 8, "offset": 12, "repeat": 36}
d = Path(__file__).resolve().parents[1]
out = d / "results/d30"
name = "M1-Max-oMLX-D30"
profiles = ["code_python", "code_mixed", "novel_en"]
labels = dict(code_python="Python", code_mixed="混合代码", novel_en="英文")


def read(path):
    return [json.loads(s) for s in (d / "results" / path).read_text().splitlines()]


def write(file, rows):
    with (out / file).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    refs = {}
    for path in ["d19/serial.jsonl", "d25/verify.jsonl", "d25/holdout.jsonl"]:
        for r in read(path):
            n = r["prompt_tokens"]
            if (
                (n == 512 and path.startswith("d19"))
                or (
                    n == 512
                    and "holdout" in path
                    and not r["warm"]
                    and r["mode"] == "base"
                )
                or (n == 8192 and r.get("mode") == "boost" and not r["warm"])
            ):
                key = (n, r["profile"], r["trial"])
                assert refs.setdefault(key, r["ids"]) == r["ids"]
    rows = []
    for tag, expected in counts.items():
        data = read(f"d30/{tag}.jsonl")
        assert len([r for r in data if not r["warm"]]) == expected
        for r in data:
            if r["warm"]:
                continue
            n, p, j = r["prompt_tokens"], r["profile"], r["trial"]
            if tag in ("offset", "repeat"):
                refs.setdefault((n, p, j), r["ids"])
            assert (
                len(r["ids"]) == r["completion_tokens"]
                and (len(r["ids"]) == 128 or tag in ("offset", "repeat"))
                and r["ids"] == refs[n, p, j]
                and r["divergence"] is None
            )
            assert not r["cached_tokens"] and r["hits"] == (22 if n == 8192 else 0)
            variant = r["mode"]
            assert r["tile"] == 72
            hs = r["head_stats"]
            calls = hs.get("calls", 0)
            fused = sum(r["fused_hits"].values())
            if variant in ("both", "fused"):
                assert fused
            if tag == "head" and variant != "base":
                assert calls
            m = r["metrics"]
            rows.append(
                dict(
                    tag=tag,
                    partial_calls=calls,
                    original_calls=hs.get("fallback", 0)
                    if variant not in ("base", "fused")
                    else None,
                    extra=hs.get("extra", 0),
                    prefix=hs.get("prefix", 0),
                    moe_calls=fused,
                    accepted=r.get("accepted"),
                    proposed=r.get("proposed"),
                    sha256=r.get("prompt_sha"),
                    variant=variant,
                    profile=p,
                    trial=j,
                    serial=r["serial"],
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
                    **gaps(r),
                )
            )
    write(name + ".csv", rows)
    return rows


def micro():
    data = []
    moe = []
    heads = []

    def add(stage, profile, k, stats, n):
        for j, r in enumerate(stats["measurements"]):
            data.append(
                dict(
                    stage=stage,
                    case=profile,
                    variant=k,
                    rep=j + 1,
                    units_per_batch=n,
                    us_per_unit=r["us"],
                    metal_us_per_unit=r["metal_ms"] * 1000 / n,
                    cpu_s=r["user_s"] + r["sys_s"],
                    footprint_bytes=r["footprint_peak"],
                    read_bytes=r["disk_read"],
                    write_bytes=r["disk_write"],
                )
            )
        return median(r["us"] for r in stats["measurements"])

    for r in read("d30/replay.jsonl"):
        n = r["rows"]
        times = {}
        for k, st in r["stats"].items():
            if k == "short":
                assert st["mismatch"] > 0 and not st["measurements"]
                continue
            assert not st["mismatch"] and len(st["measurements"]) == 9
            times[k] = add("moe", n, k, st, 160)
        mode = "prevec" if n == 4 else "vec"
        moe.append(
            f"| {n} | {mode} | {times['base']:.2f} | {times[mode]:.2f} | {100 * (1 - times[mode] / times['base']):+.2f}% | {r['stats']['short']['mismatch']} |"
        )
    for r in read("d30/shadow.jsonl"):
        assert r["score_diff"] == 0 and r["n"] == 48
        p = labels[r["profile"]]
        times = {}
        vals = []
        for k, st in r["stats"].items():
            assert len(st["measurements"]) == 7
            times[k] = add("head", r["profile"], k, st, 48)
            vals.append(f"{times[k]:.0f} / {st['match']}")
        heads.append(f"| {p} | " + " | ".join(vals) + " |")
    write("kernel.csv", data)
    return "\n".join(moe), "\n".join(heads)


def pooled(rows):
    table = []
    for tag in ("verify", "offset", "repeat"):
        data = [r for r in rows if r["tag"] == tag and r["profile"].startswith("code_")]
        if not data:
            continue
        base = [r for r in data if r["variant"] == "base"]
        for v in ("base", "guard", "both"):
            rs = [r for r in data if r["variant"] == v]
            if not rs:
                continue
            assert len(rs) == len(base)
            assert all(a["sha256"] == b["sha256"] for a, b in zip(base, rs))
            hits = sum(r["partial_calls"] > 0 for r in rs)
            gains = [(r["decode"] / a["decode"] - 1) * 100 for a, r in zip(base, rs)]
            wins = sum(g > 0 for g in gains)
            values = " | ".join(
                f"{median(r[key] for r in rs):.3f}"
                for key in (
                    "prefill",
                    "decode",
                    "total_s",
                    "cpu_s",
                    "gpu_decode_ms",
                    "footprint_GiB",
                    "read_MiB",
                    "write_MiB",
                )
            )
            change = (
                f"{wins}/{len(rs)} | {median(gains):+.2f}%" if v != "base" else "— | —"
            )
            table.append(f"| {tag} | {v} | {hits}/{len(rs)} | {change} | {values} |")
    return "\n".join(table)


def report():
    rows = collect()
    groups = []
    pairs = []
    for tag in counts:
        for p in profiles:
            cases = [r for r in rows if r["tag"] == tag and r["profile"] == p]
            if not cases:
                continue
            base = [r for r in cases if r["variant"] == "base"]
            for v in ("base", "fused", "p8", "h8", "h32", "h64", "guard", "both"):
                rs = [r for r in cases if r["variant"] == v]
                if not rs:
                    continue
                fn = mean if tag == "long" else median
                vals = " | ".join(
                    f"{fn(r[k] for r in rs):.2f}"
                    for k in [
                        "ttft_ms",
                        "prefill",
                        "decode",
                        "total_s",
                        "cpu_s",
                        "gpu_ms",
                        "gpu_decode_ms",
                        "footprint_GiB",
                        "read_MiB",
                        "write_MiB",
                    ]
                )
                groups.append(
                    f"| {tag} | {labels[p]} | {v} | {len(rs)} | {sum(r['partial_calls'] for r in rs)} | {vals} |"
                )
                if v in ("both", "fused") or (v == "guard" and tag == "repeat"):
                    assert len(base) == len(rs)
                    for a, b in zip(base, rs):
                        assert a["trial"] == b["trial"]
                        assert a["sha256"] == b["sha256"]
                        pairs.append(
                            f"| {tag} | {labels[p]} | {a['trial']} | {v} | {a['serial']} / {b['serial']} | {a['decode']:.1f} | {b['decode']:.1f} | {(b['decode'] / a['decode'] - 1) * 100:+.1f}% | {b['partial_calls']} | {(a['total_s'] - b['total_s']) * 1000:+.0f} |"
                        )
    if "offset" in counts:
        assert len({r["sha256"] for r in rows if r["tag"] == "offset"}) == 6
    if "repeat" in counts:
        assert {r["sha256"] for r in rows if r["tag"] == "repeat"} == {
            r["sha256"] for r in rows if r["tag"] == "offset"
        }
    moe, heads = micro()
    for v in ("base", "both"):
        http = json.loads((out / f"http-{v}.json").read_text())
        assert len(http) == 4 and all(
            z["actual"].strip() == z["expected"] for z in http[:2]
        )
        if v == "base":
            baseline = http
        else:
            assert all(a["actual"] == b["actual"] for a, b in zip(baseline, http))
    template = (d / "d30/summary.md").read_text()
    for k, v in dict(
        pooled=pooled(rows),
        main="\n".join(groups),
        pairs="\n".join(pairs),
        moe=moe,
        heads=heads,
        requests=str(len(rows)),
        tokens=str(sum(r["completion"] for r in rows)),
    ).items():
        template = template.replace("{{" + k + "}}", v)
    (out / (name + ".md")).write_text(template)
    print(*groups, sep="\n")


if __name__ == "__main__":
    report()
