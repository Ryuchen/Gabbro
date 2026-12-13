"""Measure nonterminal depth-one cycles and their successors."""

import csv
import json
import sys
from pathlib import Path
from statistics import median


def analyze(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = []
    for row in rows:
        if row["trial"] < 1 or row["mode"] not in ("all", "gdn"):
            continue
        cycles = row["cycles"]
        assert all(
            k == 1 and not copied and len(ids) in (1, 2)
            for _, _, ids, k, copied in cycles
        )
        decisions = [len(step[2]) == 2 for step in cycles[:-1]]
        entry = dict(
            profile=row["profile"],
            mode=row["mode"],
            trial=row["trial"],
            decisions=len(decisions),
            accepted=sum(decisions),
            cycles=len(cycles),
            tokens_per_cycle=sum(len(z[2]) for z in cycles) / len(cycles),
        )
        for kind, keep in (("after_accept", True), ("after_reject", False)):
            times = [
                c[0]
                for flag, c in zip(decisions[:-1], cycles[1:-1], strict=True)
                if flag == keep
            ]
            entry[kind + "_n"] = len(times)
            entry[kind + "_ms"] = round(median(times), 5) if times else None
        result.append(entry)
    with path.with_suffix(".cycles.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    for name in sorted({(r["profile"], r["mode"]) for r in result}):
        rr = [r for r in result if (r["profile"], r["mode"]) == name]
        print(
            *name,
            len(rr),
            rr[0]["accepted"],
            rr[0]["decisions"],
            *[
                round(median(r[k] for r in rr), 4)
                for k in ("tokens_per_cycle", "after_accept_ms", "after_reject_ms")
            ],
        )
    return result


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
