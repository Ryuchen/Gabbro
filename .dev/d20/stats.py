import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parents[1] / "results/d20"


def load(name):
    return list(map(json.loads, (out / (name + ".jsonl")).read_text().splitlines()))


def show(tag="decode", trace="commands"):
    groups = defaultdict(list)
    table = load(tag)
    bystep = {r["step"]: r for r in table}
    for r in table:
        r.update(buffers=0)
    with (out / (trace + ".tsv")).open() as f:
        for line in f:
            j, ts, _, _, names = line.split("\t", 4)
            r = bystep[int(j)]
            if names.strip() and r["cycles"][0][0] <= float(ts) <= r["cycles"][-1][1]:
                r["buffers"] += 1
    for r in table:
        if not r["trial"]:
            continue
        r["depth2"] = sum(c[2] == 2 for c in r["cycles"])
        r["verify_ms"] = round(median((c[1] - c[0]) * 1000 for c in r["cycles"]), 3)
        groups[r["profile"], r["mode"]].append(r)
    for (profile, mode), group in sorted(groups.items()):
        print(
            profile,
            mode,
            len(group),
            [r["gen_tps"] for r in group],
            *[
                median(r[k] for r in group)
                for k in ("gen_tps", "buffers", "depth2", "verify_ms")
            ],
            sum(r["first"] is None for r in group),
        )
    keys = [
        "step",
        "profile",
        "trial",
        "mode",
        "gen_tps",
        "ttft_ms",
        "buffers",
        "depth2",
        "verify_ms",
        "first",
    ]
    with (out / (tag + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in table if r["trial"])


if __name__ == "__main__":
    show()
