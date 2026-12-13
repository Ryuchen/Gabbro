from pathlib import Path
import statistics, json, sys
from collections import Counter, defaultdict

d = Path(".dev/results/d3")


def groups(name):
    result = defaultdict(list)
    for r in map(json.loads, (d / (name + ".jsonl")).open()):
        if r["trial"]:
            result[r["profile"], r["variant"]].append(r)
    return result


for name in sys.argv[1:]:
    for (prof, v), rows in sorted(groups(name).items()):
        times = [x["gen_tps"] for x in rows]
        print(
            prof,
            v,
            round(statistics.median(times), 2),
            times,
            dict(Counter(x["sha"][:6] for x in rows)),
            dict(Counter(e[0] for x in rows for e in x.get("events", []))),
        )
