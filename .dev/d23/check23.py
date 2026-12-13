"""Recompute the aggregate table and verify matching prompt configurations and token IDs."""

import csv
import json
from collections import Counter
from statistics import mean, median

from stats23 import analyze, out, rows

d = out.parents[1]
name = "M1-Max-oMLX-D23"
profiles = ("novel_en", "code_python")


def valid():
    controls = {
        r["profile"]: r["ids"]
        for r in rows("../d20/long")
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }
    assert sorted(controls) == sorted(profiles)

    def compare(r):
        assert (
            len(r["ids"]) == r["completion_tokens"] == 32
            and r["ids"] == controls[r["profile"]]
        )
        assert (
            r["chunks"] == [8192, 8191]
            and r["prompt_tokens"] == 16384
            and r["cached_tokens"] == 0
        )

    stats = json.loads((out / "stats.json").read_text())
    assert stats == [r for tag in ("native", "detail") for r in analyze(tag)]
    for tag in ("native", "detail", "modules"):
        assert [r["profile"] for r in rows(tag)] == list(profiles)
        for r in rows(tag):
            compare(r)
            if tag == "modules":
                counts = Counter(k for k, *_ in r["events"])
                assert counts == dict(
                    qsa=20, moe=80, hc=160, ple=2, gdn=60, gate_up=80, down=80
                )
    for r in stats:
        assert 0 < r["busy"] < r["ttft_ms"] + 2 and 0 <= r["ple_overlap"] <= r["ple_ms"]
    samples = json.loads((out / "qsa.json").read_text())
    assert len(samples) == 6
    for s in samples:
        assert all(len(s["times"][str(k)]) == 7 for k in (64, 65))
    data = rows("compare")
    for r in data:
        compare(r)
    assert len(data) == 10
    for p in profiles:
        a = [r for r in data if r["profile"] == p]
        order = ["base", "direct"] if p == profiles[0] else ["direct", "base"]
        assert [r["mode"] for r in a] == ["audit", *order, *reversed(order)]
        assert all(r["calls"] == a[0]["calls"] for r in a) and len(a[0]["calls"]) == 44
        for mode in ("base", "direct"):
            g = [r for r in a if r["mode"] == mode]
            print(
                p,
                mode,
                *(
                    round(mean(r[k] for r in g), 2)
                    for k in ["ttft_ms", "processing_tps", "gen_tps", "ple_ms"]
                ),
            )
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "profile",
                "seq",
                "mode",
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "ttft_ms",
                "processing_tps",
                "ple_ms",
                "gen_tps",
                "peak_memory_bytes",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(r for r in data if r["mode"] != "audit")
    assert "17 passed" in (out / "unit.log").read_text()
    moe = rows("moe")
    assert len(moe) == 34
    for p in profiles:
        (done,) = [r for r in moe if r["profile"] == p and r.get("mode") == "audit_moe"]
        compare(done)
        assert len(done["real"]) == 8
        real = done["real"]
        assert all(len(call["times"][k]) == 4 for call in real for k in ("64", "65"))
        a, b = [sum(median(call["times"][k]) for call in real) for k in ("64", "65")]
        print(
            p,
            "QSA paired replay",
            round(a, 2),
            round(b, 2),
            round(100 * (1 - b / a), 2),
        )
        for label in ("gate_up", "down"):
            part = [r for r in moe if r["profile"] == p and r.get("label") == label]
            assert len(part) == 8 and {(r["layer"], r["routes"]) for r in part} == {
                (layer, n) for layer in (0, 13, 26, 39) for n in (65536, 65528)
            }
            assert all(len(r["times"][str(k)]) == 5 for r in part for k in range(1, 7))
            print(
                p,
                label,
                [
                    round(mean(median(r["times"][str(k)]) for r in part), 3)
                    for k in range(1, 7)
                ],
            )
    print("All checks passed")


if __name__ == "__main__":
    valid()
