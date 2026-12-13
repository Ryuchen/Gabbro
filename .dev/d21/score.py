import csv
import json
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1]
out = d / "results/d21"
name = "M1-Max-oMLX-D21"


def read(stem):
    return json.loads((out / (stem + ".json")).read_text())


def load(stem):
    return list(map(json.loads, (out / (stem + ".jsonl")).read_text().splitlines()))


def first(x, y):
    return next(
        (i for i, (a, b) in enumerate(zip(x, y), 1) if a != b),
        None if len(x) == len(y) else 1 + min(len(x), len(y)),
    )


def key(r):
    return r["cat"], r["j"], r["turn"]


def score():
    data = load("off") + load("mtp")
    runs = {
        m: {key(r): r for r in data if r["mode"] == m}
        for m in ["off", "base", "paired"]
    }
    assert len(data) == 45 and len(runs["off"]) == 15
    results = {}
    for m, rows in runs.items():
        assert rows.keys() == runs["off"].keys()
        for k, r in rows.items():
            ref = runs["off"][k]
            assert r["sha"] == ref["sha"] and not r["cached_tokens"]
            r["first"] = first(ref["ids"], r["ids"])
            assert r["first"] is None
        values = {}
        for cat in ["zh", "code", "agent"]:
            sub = [v for k, v in rows.items() if k[0] == cat and not k[2]]
            latencies = [
                v["e2e_latency_s"]
                + (rows[cat, v["j"], 1]["e2e_latency_s"] if cat == "agent" else 0)
                for v in sub
            ]
            values[cat] = dict(
                tps=median(r["gen_tps"] for r in sub),
                ttft=median(r["ttft_ms"] for r in sub),
                latency=median(latencies),
                ok=sum(bool(r["ok"]) for r in sub) if cat != "code" else None,
                wins=sum(r["gen_tps"] > runs["base"][key(r)]["gen_tps"] for r in sub),
            )
        print(m, values, sum(len(v["ids"]) for v in rows.values()))
        results[m] = values
    (out / "stats.json").write_text(json.dumps(results, indent=2))
    keys = [
        "cat",
        "j",
        "turn",
        "mode",
        "prompt_tokens",
        "completion_tokens",
        "ttft_ms",
        "gen_tps",
        "e2e_latency_s",
        "ok",
        "first",
        "sha",
    ]
    with (out / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(data, key=key))
    for k in ["trace", "retiled"]:
        r = read(k)
        assert len(r["metrics"]) == 160
        print(
            k,
            first(r["result"]["8192"]["ids"], r["result"]["16384"]["ids"]),
            next((k, v) for k, v in r["metrics"].items() if v["rows"]),
        )
    r = read("shared")
    assert len(r["metrics"]) == 160 and not any(r["metrics"].values())
    assert (
        r["hits"] == 100
        and r["result"]["ids"]
        == read("ref")["result"]["ids"]
        == read("trace")["result"]["8192"]["ids"]
    )
    assert read("expert")["shared_expert_gate"]["elements"] == 9
    gates = read("gdn")["16383"]
    assert [gates[k]["elements"] for k in ("q", "k", "v", "a", "b", "final")] == [
        0,
        0,
        0,
        674,
        695,
        915267,
    ]
    for k, pos in [("trace", 15), ("retiled", 5)]:
        row = read(k)["result"]
        assert first(row["8192"]["ids"], row["16384"]["ids"]) == pos
    long = load("check-shared")
    assert len(long) == 4
    prev = {
        r["profile"]: r["ids"]
        for r in load("../d20/long")
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }
    for prof in ("novel_en", "code_python"):
        a, b = sorted(
            [r for r in long if r["profile"] == prof], key=lambda x: x["step"]
        )
        assert (
            a["chunks"] == [8192, 8191] and b["chunks"] == [16383] and b["hits"] == 100
        )
        assert not a["cached_tokens"] and not b["cached_tokens"]
        pos = first(a["ids"], b["ids"])
        assert a["ids"] == prev[prof] and len(b["ids"]) == 32
        print(
            prof,
            "first",
            pos,
            "ttft",
            a["ttft_ms"],
            b["ttft_ms"],
            round(100 * (b["ttft_ms"] / a["ttft_ms"] - 1), 2),
            "peak",
            *[round(r["peak_memory_bytes"] / 2**30, 3) for r in (a, b)],
        )
    with (out / "prefill.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "profile",
                "step",
                "chunks",
                "hits",
                "first",
                "ttft_ms",
                "processing_tps",
                "peak_memory_bytes",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(long)


if __name__ == "__main__":
    score()
