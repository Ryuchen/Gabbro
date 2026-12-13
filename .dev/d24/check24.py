"""Recompute resource metrics and validate the run against D20 references."""

import csv
import json
from statistics import mean

from stats24 import coverage, load, out, summarize

name = "M1-Max-oMLX-D24"
d = out.parents[1]
orders = {
    "overlap": "base-en async-py async-en base-py base-en async-py",
    "resident": "hot-en hot-py base-en pending-en hot-en hot-py pending-py base-py hot-en pending-en base-en base-py pending-py hot-py",
    "compact": "hot-en hot-py hot-en hot-py",
}


def validate():
    refs = {
        r["profile"]: r["ids"]
        for r in load("../d20/long")
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }
    assert "16 passed" in (out / "unit.log").read_text()
    table = []
    for tag, order in orders.items():
        data = load(tag)
        assert len(data) == len(order.split())
        for i, (r, job) in enumerate(zip(data, order.split(), strict=True), 1):
            m, p = job.split("-")
            assert r["serial"] == i and r["mode"] == m
            assert r["profile"] == ("novel_en" if p == "en" else "code_python")
            assert (
                r["ids"] == refs[r["profile"]]
                and len(r["ids"]) == r["completion_tokens"] == 32
            )
            assert (
                r["prompt_tokens"] == 16384
                and r["cached_tokens"] == 0
                and r["chunks"] == [8192, 8191]
            )
            assert r["start"] < r["first"] < r["end"]
            assert r["gpu"] == sorted(r["gpu"])
            assert sorted(ev[3] for ev in r["events"] if ev[0] == "assemble") == [
                131056,
                131072,
            ]
            assert [ev[4] for ev in r["events"] if ev[0] == "gather"] == [True, True]
            s = summarize(r)
            for key, stop in [("gpu_prefill_ms", "first"), ("gpu_ms", "end")]:
                assert s[key] == coverage(r["gpu"], r["start"], r[stop]) and s[key] > 0
            assert (
                s["samples"] >= 2
                and s["cpu_s"] > 0
                and min(s["disk_read"], s["disk_write"]) >= 0
            )
            assert (
                s["footprint_peak"] >= s["footprint_start"] > 0
                and s["rss_peak"] >= s["rss_start"] > 0
                and s["peak_memory_bytes"] > 0
            )
            assert s["ple_exposed_ms"] >= -0.01
            if m == "hot":
                assert 0 < s["retained_bytes"] <= s["budget"] == 32 * 2**20
                assert (
                    s["requested"] == 262128
                    and s["hits"] + s["distinct_reads"] <= s["requested"]
                )
                assert s["retained_bytes"] == s["entries"] * (
                    92 if tag == "compact" else 96
                )
            phase = "first" if i <= 2 else "repeat"
            table.append(
                dict(
                    suite=tag,
                    phase=phase,
                    **s,
                    prompt_tokens=r["prompt_tokens"],
                    output_tokens=r["completion_tokens"],
                    cached_tokens=r["cached_tokens"],
                )
            )
    trial = (out / "trial.log").read_text().splitlines()
    assert [s for s in trial if s.isdigit()] == ["73591", "48126"]
    a, b = [json.loads(s) for s in trial if s.startswith("{")]
    assert a["direct_calls"] and b["direct_calls"] and 0 < b["hits"] < b["requested"]
    print("Chinese", a["direct_calls"], b["direct_calls"], b["hits"], b["requested"])
    fields = list(dict.fromkeys(k for row in table for k in row))
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print("Verified", len(table), "requests")
    return table


def groups(table):
    for tag, mode in [
        ("resident", "base"),
        ("resident", "pending"),
        ("resident", "hot"),
        ("compact", "hot"),
    ]:
        rows = [
            s
            for s in table
            if s["suite"] == tag and s["phase"] == "repeat" and s["mode"] == mode
        ]
        print(
            tag,
            mode,
            len(rows),
            {
                k: round(mean(s[k] for s in rows), 3)
                for k in (
                    "ttft_ms",
                    "processing_tps",
                    "gen_tps",
                    "ple_exposed_ms",
                    "cpu_s",
                    "gpu_gap_ms",
                    "assemble_ms",
                )
            },
        )


if __name__ == "__main__":
    groups(validate())
