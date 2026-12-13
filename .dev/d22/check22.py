import csv
import json
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1]
out = d / "results/d22"
name = "M1-Max-oMLX-D22"


def read(file):
    return json.loads((out / (file + ".json")).read_text())


def check():
    dispatch = {
        int(tag): label
        for tag, _, _, _, label in (
            line.split("\t", 4)
            for line in (out / "dispatch.tsv").read_text().splitlines()
        )
        if "qmm_t" in label
    }
    for n in (1, 32):
        assert "qmm_t_splitk" in dispatch[100000 * n + 8192]
        assert "qmm_t_float16" in dispatch[100000 * n + 8193]
    assert len(read("metal")["metrics"]) == 160 and not any(
        read("metal")["metrics"].values()
    )
    assert (
        read("metal")["result"]["ids"]
        == read("ref")["result"]["ids"]
        == read("capture")["ids"]
    )
    for group in [read("fast")["ab"], read("bench")["s"]]:
        for tag, r in group.items():
            assert len(r["us"]) == 7
            assert (sum(r["diff"]) != 0) == (tag == "wide")
        for tag in ["wide", "tiled", "4x4" if "4x4" in group else "1x1"]:
            med = median(group[tag]["us"])
            print(tag, med, round(100 * (med / median(group["tiled"]["us"]) - 1), 2))
    t = read("replay")
    for k, v in t.items():
        assert len(v) == 15
        print(
            "replay",
            k,
            median(v),
            round(100 * (median(v) / median(t["tiled"]) - 1), 2),
            sum(x < y for x, y in zip(v, t["tiled"])),
        )
    rows = list(map(json.loads, (out / "e2e.jsonl").read_text().splitlines()))
    refs = {
        r["profile"]: r["ids"]
        for r in map(
            json.loads, (d / "results/d20/long.jsonl").read_text().splitlines()
        )
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }
    assert len(rows) == 6
    second = list(map(json.loads, (out / "repeat.jsonl").read_text().splitlines()))
    assert [r["mode"] for r in second] == ["tiled", "metal"]
    for phase, group in [("first", rows), ("repeat", second)]:
        for prof in sorted({r["profile"] for r in group}):
            runs = {r["mode"]: r for r in group if r["profile"] == prof}
            expected = (
                {"metal", "tiled"} if phase == "repeat" else {"metal", "tiled", "base"}
            )
            assert set(runs) == expected
            for mode, r in runs.items():
                assert not r["cached_tokens"] and len(r["ids"]) == 32
                assert r["ids"] == refs[prof] and r["first"] is None
                assert r["chunks"] == ([8192, 8191] if mode == "base" else [16383])
                assert r["hits"] == {"base": 0, "tiled": 100, "metal": 70}[mode]
                r["phase"] = phase
                r["peak_gib"] = round(r["peak_memory_bytes"] / 2**30, 3)
                r["versus_tiled_ms"] = round(r["ttft_ms"] - runs["tiled"]["ttft_ms"], 1)
                r["versus_base_ms"] = (
                    round(r["ttft_ms"] - runs["base"]["ttft_ms"], 1)
                    if "base" in runs
                    else None
                )
                print(
                    prof, mode, r["ttft_ms"], r["versus_tiled_ms"], r["versus_base_ms"]
                )
    rows.extend(second)
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "phase",
                "profile",
                "mode",
                "prompt_tokens",
                "completion_tokens",
                "chunks",
                "hits",
                "first",
                "ttft_ms",
                "versus_tiled_ms",
                "versus_base_ms",
                "processing_tps",
                "gen_tps",
                "peak_gib",
            ],
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    check()
