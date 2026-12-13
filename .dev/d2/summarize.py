from pathlib import Path
import statistics, json, sys
from collections import defaultdict, Counter

for name in sys.argv[1:]:
    f = Path(".dev/results/d2") / (name + ".jsonl")
    if not f.exists():
        f = Path(".dev/results/decode") / (name + ".jsonl")
    d = defaultdict(list)
    for r in map(json.loads, f.open()):
        if r["trial"]:
            d[r["profile"], r["variant"]].append(r)
    for key, runs in d.items():
        tg = [r["gen_tps"] for r in runs]
        print(key, statistics.median(tg), tg, dict(Counter(r["sha"][:7] for r in runs)))
