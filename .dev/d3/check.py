from pathlib import Path
import json
from statistics import median
from collections import Counter
import sys

results = Path(__file__).resolve().parents[1] / "results" / "d3"


def read(tag):
    return [
        r for r in map(json.loads, (results / (tag + ".jsonl")).open()) if r["trial"]
    ]


def stat(samples, metric="gen_tps"):
    return round(median(x[metric] for x in samples), 3)


def summary(tags):
    rows = [row for tag in tags for row in read(tag)]
    for p in sorted(set(r["profile"] for r in rows)):
        sub = [r for r in rows if r["profile"] == p]
        assert len({r["prompt_hash"] for r in sub}) == 1
        assert all(r["cached_tokens"] == 0 for r in sub)
        print(
            p,
            sub[0]["prompt_tokens"],
            "output matches",
            Counter(x["correct"] for x in sub),
        )
        groups = {
            v: sorted([x for x in sub if x["variant"] == v], key=lambda x: x["trial"])
            for v in ("main", "stock", "tile")
        }
        for v, s in groups.items():
            if not s:
                continue
            assert len(s) == len(groups["stock"])
            widths = Counter()
            for r in s:
                widths.update(r["widths"])
            print(
                v,
                [r["gen_tps"] for r in s],
                stat(s),
                stat(s, "tpot_ms"),
                stat(s, "ttft_ms"),
                Counter(x["sha"][:10] for x in s),
                dict(widths),
            )
        a, b = groups["stock"], groups["tile"]
        print(
            "gain",
            round((stat(b) / stat(a) - 1) * 100, 2),
            "wins",
            sum(x["gen_tps"] < y["gen_tps"] for x, y in zip(a, b)),
            "matching",
            sum(x["text"] == y["text"] for x, y in zip(a, b)),
        )


if __name__ == "__main__":
    summary(sys.argv[1:])
