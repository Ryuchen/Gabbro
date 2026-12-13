from pathlib import Path
import json, statistics
from decimal import Decimal

D = Path(".dev/results/d2")


def read(name):
    return [r for r in map(json.loads, (D / (name + ".jsonl")).open()) if r["trial"]]


def mid(a, k):
    return float(statistics.median(Decimal(str(v[k])) for v in a))


def compare(name):
    rows = read(name) if name != "pooled" else read("long") + read("long2")
    for p in sorted({r["profile"] for r in rows}):
        assert len({r["prompt_hash"] for r in rows if r["profile"] == p}) == 1
        for mode in sorted({r["variant"].split("-")[1] for r in rows}, reverse=True):
            groups = [
                [
                    r
                    for r in rows
                    if r["profile"] == p and r["variant"] == s + "-" + mode
                ]
                for s in ["stock", "new"]
            ]
            if not all(groups):
                continue
            a, b = groups
            tg1, tg2 = [mid(g, "gen_tps") for g in groups]
            print(
                name,
                p,
                mode,
                tg1,
                tg2,
                round(100 * (tg2 / tg1 - 1), 2),
                "TPOT",
                [mid(g, "tpot_ms") for g in groups],
                "TTFT",
                [mid(g, "ttft_ms") for g in groups],
                "PP",
                [mid(g, "processing_tps") for g in groups],
                "hashes",
                [len({r["sha"] for r in g}) for g in groups],
                "matches",
                sum(x["sha"] == y["sha"] for x, y in zip(a, b)),
                "wins",
                sum(x["gen_tps"] < y["gen_tps"] for x, y in zip(a, b)),
            )
            print([[r["gen_tps"] for r in g] for g in groups])
            assert all(r["cached_tokens"] == 0 for r in a + b)


def failures(f):
    return {
        l.split(" - ")[0]
        for l in Path(".dev/logs/" + f + ".log").read_text().splitlines()
        if l.startswith("FAILED tests/")
    }


if __name__ == "__main__":
    for name in ["final", "long", "long2"]:
        if (D / (name + ".jsonl")).exists():
            compare(name)
    if (D / "long2.jsonl").exists():
        compare("pooled")
    if (D / "final-quality.jsonl").exists():
        rows = list(map(json.loads, (D / "final-quality.jsonl").open()))
        for name in sorted(set(r["name"] for r in rows)):
            g = [r for r in rows if r["name"] == name]
            print(
                name,
                len(g),
                sum(r["ok"] for r in g),
                len({r["text"] for r in g}),
                {r["cache"] for r in g},
            )
    for name in ["d2focused", "d2suite"]:
        if Path(".dev/logs/" + name + ".log").exists():
            print(
                name,
                "new",
                failures(name) - failures("opt-suite"),
                "previous",
                len(failures(name) & failures("opt-suite")),
            )
