"""Summarize warm trials only. Run in the project using .dev/run python."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D / "gpu"))
from analyze import load, period


def summarize(tag, rows):
    print(
        tag,
        len(rows),
        {
            k: median(r[k] for r in rows)
            for k in ("processing_tps", "gen_tps", "ttft_ms")
        },
        sorted({r.get("response_hash", r.get("sha"))[:12] for r in rows}),
    )
    assert all(r["cached_tokens"] == 0 for r in rows)


for f in sorted((D / "results/tune").glob("opt*.jsonl")):
    summarize(
        f.name.split("-")[0], [r for r in map(json.loads, f.open()) if not r["warmup"]]
    )

groups = defaultdict(list)
for f in sorted((D / "results/opt").glob("*.jsonl")):
    for r in map(json.loads, f.open()):
        if r["j"]:
            groups[(f.stem, r["mode"])].append(r)
for key, rows in groups.items():
    summarize(key, rows)

for f in sorted((D / "results/gpu").glob("submit*.jsonl")):
    data = load(f.stem)
    if not data:
        continue
    summarize(f.stem, [r for r, b in data])
    for start, end in [("start", "first"), ("first", "last")]:
        measures = [period(b, r[start], r[end])[0] for r, b in data]
        print(
            end,
            {
                k: round(median(r[k] for r in measures), 2)
                for k in ("busy", "buffers", "precommit_ms", "gap_ms")
            },
        )


def failures(path):
    return {
        l.split(" - ")[0]
        for l in path.read_text().splitlines()
        if l.startswith("FAILED tests/")
    }


logs = D / "logs"
base = failures(logs / "suite.log")
reproduced = set().union(*(failures(f) for f in logs.glob("main-*.log")))
for name in ["opt-focused.log", "opt-suite.log"]:
    f = logs / name
    if f.exists():
        print(
            f.name,
            f.read_text().splitlines()[-1],
            len(failures(f)),
            "new",
            sorted(failures(f) - base),
            "unconfirmed",
            sorted(failures(f) - reproduced),
        )
