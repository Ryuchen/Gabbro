from pathlib import Path
import json, csv, sys
from statistics import median, mean
from collections import defaultdict, Counter
from bisect import bisect_right

sys.path.insert(0, ".dev/d6")
import analysis

root = Path(".dev/results/d7")
analysis.root = root


def read(tag):
    return list(map(json.loads, (root / (tag + ".jsonl")).open()))


def group(image):
    if image == "python3.11":
        return "python"
    if image == "libmlx.dylib":
        return "mlx"
    if image.startswith("core.cpython-"):
        return "binding"
    if image in ("AGXMetalG13X", "Metal", "IOGPU", "IOKit"):
        return "driver"
    if image == "libsystem_malloc.dylib":
        return "malloc"
    return "other"


def pc():
    requests = {
        r["serial"]: r
        for r in read("profile")
        if r["trial"] and r["variant"].endswith("@sample")
    }
    ts = defaultdict(list)
    for line in (root / "profile.tsv").open():
        key, h, s, e, _ = line.split()
        i = int(key)
        if i not in requests:
            continue
        ts[i].extend([(float(h), 1, 0), (float(s), -1, 1), (float(e), 0, -1)])
    phases = {}
    for i, events in ts.items():
        a = []
        b = []
        q = g = 0
        for t, dq, dg in sorted(events):
            q += dq
            g += dg
            a.append(t)
            b.append("gpu" if g else "queued" if q else "empty")
        phases[i] = a, b
    counts = Counter()
    symbols = Counter()
    for line in (root / "profile.pc").open():
        key, t, state, image, symbol = line.rstrip().split("\t")
        i = int(key)
        t = float(t)
        if i not in requests:
            continue
        r = requests[i]
        a, b = phases[i]
        phase = b[bisect_right(a, t) - 1]
        z = next((z for z in r["cycles"] if z[0] <= t < z[1]), None)
        if not z:
            continue
        part = group(image) if state == "1" else "not-running"
        counts[i, phase, part] += 1
        if part == "python":
            symbols[symbol] += 1
    return requests, counts, symbols


def summarize(tag):
    d = list(analysis.load(tag))
    for r in read(tag):
        if not r["trial"]:
            continue
        rows = [
            x for x in d if all(x[k] == r[k] for k in ("profile", "variant", "trial"))
        ]
        yield dict(
            run=tag,
            profile=r["profile"],
            trial=r["trial"],
            mode=r["variant"].split("@")[1],
            serial=r["serial"],
            tps=r["gen_tps"],
            ttft_ms=r["ttft_ms"],
            cycles=len(rows),
            slow=sum(x["ms"] > 40 for x in rows),
            **{
                k: round(median(x[k] for x in rows), 5)
                for k in "ms cpu proc gpu queued empty inst".split()
            },
            sha=r["sha"],
        )


if __name__ == "__main__":
    req, count, symbols = pc()
    print(symbols.most_common(9))
    for d in [None] + list(req):
        c = Counter()
        for (i, p, k), n in count.items():
            if d == None or i == d:
                c[k] += n
        active = c.total() - c["not-running"]
        print(d, c, "py", round(c["python"] * 100 / active, 2))
    for phase in ("gpu", "queued", "empty"):
        c = Counter()
        for (i, p, k), n in count.items():
            if p == phase:
                c[k] += n
        print(phase, c)
    for row in summarize("profile"):
        print(
            *(
                row[k]
                for k in "profile mode trial tps ms cpu proc gpu queued empty inst".split()
            )
        )
