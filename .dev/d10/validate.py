"""Validate the measurements, including matching generation traces."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parents[1]


def load(path):
    return [
        json.loads(line) for line in (D / "results" / path).read_text().splitlines()
    ]


def pairs(name, modes, audit, reps):
    data = load(f"d9/{name}.jsonl")
    for profile in ("code_python", "novel_en"):
        records = [r for r in data if r["profile"] == profile]
        (check,) = [r for r in records if r["mode"] == audit]
        g = check["graph"]
        assert g["router_calls"] == 40 * len(check["cycles"]) and g[
            "equal"
        ] == 23 * len(check["cycles"])
        assert g["hc_checked"] >= 158 * len(check["cycles"])
        if audit == "audit_q3":
            assert (
                g["q3_active"]
                and g["packed_layers"] == 40
                and g["packed_bytes"] == 40 * 288 * 2**20
            )
        ref = None
        for mode in modes:
            rows = [r for r in records if r["mode"] == mode and r["trial"] > 0]
            assert [r["trial"] for r in rows] == list(range(1, reps + 1))
            for r in rows:
                trace = (r["sha"], [c[2:] for c in r["cycles"]])
                if ref is None:
                    ref = trace
                assert ref == trace
                g = r["graph"]
                assert (
                    g["hc_active"]
                    and g["plans"] == 49
                    and g["router_calls"] == len(r["cycles"])
                )
                assert g["router_simdgroups"] == (32 if mode == "all" else 16)
                assert g["hc_tuned"] == (mode != "all")
                assert g["reused"] == 29 * len(r["cycles"]) and g[
                    "segments"
                ] == 20 * len(r["cycles"])
                if audit == "audit_q3":
                    assert g["q3_active"] == (mode == "q3") and g["packed_layers"] == 40
                assert (
                    r["completion_tokens"] == 128
                    and r["cached_tokens"] == 0
                    and r["starts"] == 1
                )
                assert g["fused"] == len(r["cycles"])
            print(
                name,
                profile,
                mode,
                [r["gen_tps"] for r in rows],
                median(r["gen_tps"] for r in rows),
                round(median(median(c[0] for c in r["cycles"]) for r in rows), 4),
            )


def prefill(long_tag, warm_tag):
    data = load(f"d10/{long_tag}.jsonl")
    assert len(data) == 9
    assert data[0]["checked"] == len(data[0]["calls"]) > 0
    out = []
    for n in (8192, 16384):
        full = [r for r in data if r["length"] == n]
        assert len(set(r["sha"] for r in full)) == 1
        for key in sorted({(r["step"], r["tile"]) for r in full}):
            v = [r for r in full if (r["step"], r["tile"]) == key]
            assert len(v) == 2
            for r in v:
                assert (
                    r["cached_tokens"] == 0
                    and r["calls"]
                    and max(r["chunks"]) == min(n - 1, r["step"])
                )
                out.append(
                    {
                        k: r[k]
                        for k in (
                            "length",
                            "trial",
                            "step",
                            "tile",
                            "chunks",
                            "ttft_ms",
                            "processing_tps",
                            "peak_memory_bytes",
                            "sha",
                        )
                    }
                )
            print(
                n,
                key,
                v[0]["chunks"],
                len(v[0]["calls"]),
                median(r["processing_tps"] for r in v),
                median(r["ttft_ms"] for r in v),
                round(max(r["peak_memory_bytes"] for r in v) / 2**30, 3),
            )
    warm = load(f"d10/{warm_tag}.jsonl")
    assert len(warm) == 8 and len({r["sha"] for r in warm + data[1:5]}) == 1
    for tile in (64, 65):
        rows = [r for r in warm if r["tile"] == tile]
        assert [r["trial"] for r in rows] == [0, 1, 2, 3]
        for r in rows:
            assert (
                r["chunks"] == [8191]
                and r["cached_tokens"] == 0
                and len(r["calls"]) == 22
            )
            out.append({k: r[k] for k in out[0]})
        print(
            "warm",
            tile,
            [r["processing_tps"] for r in rows],
            median(r["ttft_ms"] for r in rows[1:]),
        )
    for i, r in enumerate(out):
        r["run"] = "long" if i < 8 else "warm"
    with (
        D
        / "results/d10"
        / ("prefill.csv" if long_tag == "long" else f"{long_tag}-prefill.csv")
    ).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    occ, layout, long_tag, warm_tag = sys.argv[1:] or (
        "occupancy",
        "layout",
        "long",
        "warm",
    )
    pairs(occ, ("all", "tuned"), "audit_tuned", 3)
    pairs(layout, ("tuned", "q3"), "audit_q3", 3)
    prefill(long_tag, warm_tag)
