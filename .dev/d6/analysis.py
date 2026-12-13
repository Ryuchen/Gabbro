import sys, json, csv
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median

root = Path(".dev/results/d6")


def load(tag):
    rows = [json.loads(s) for s in (root / (tag + ".jsonl")).read_text().splitlines()]
    buffers = defaultdict(list)
    for line in (root / (tag + ".tsv")).open():
        key, *data = line.split()
        buffers[int(key)].append(tuple(map(float, data)))
    for r in rows:
        series = buffers[r["serial"]]
        assert series
        events = []
        for h, s, e, d in series:
            assert h <= s <= e <= d, (h, s, e, d)
            events.extend([(h, 1, 0), (s, -1, 1), (e, 0, -1)])
        events.sort()
        i = q = g = 0
        for num, z in enumerate(r["cycles"], 1):
            t, end, k, a, *vals = z
            x = t
            times = [0, 0, 0]
            commits = 0
            while i < len(events) and events[i][0] < end:
                w, dq, dg = events[i]
                if w >= t:
                    times[2 if g else 1 if q else 0] += w - x
                    x = w
                    commits += int(dq > 0)
                g += dg
                q += dq
                i += 1
            times[2 if g else 1 if q else 0] += end - x
            names = "cpu proc major minor input voluntary involuntary backbone sample head cache".split()
            if len(vals) > len(names):
                names += "usage ptime inst pinst clocks pclocks page_wait bytes_read runnable busy idle qos".split()
            dt = (end - t) * 1000
            gc = sum(
                1 for c, phase, _ in r["events"] if t <= c < end and phase == "start"
            )
            yield dict(
                run=tag,
                profile=r["profile"],
                variant=r["variant"],
                trial=r["trial"],
                cycle=num,
                depth=k,
                accept=a,
                tps=r["gen_tps"],
                ms=round(dt, 5),
                gpu=round(times[2] * 1e3, 5),
                queued=round(times[1] * 1e3, 5),
                empty=round(times[0] * 1e3, 5),
                commits=commits,
                gc=gc,
                **dict(zip(names, vals, strict=True)),
            )


def summary(rows):
    for (p, v, j), c in __import__("itertools").groupby(
        rows, lambda z: (z["profile"], z["variant"], z["trial"])
    ):
        c = list(c)
        slow = [x for x in c if x["ms"] > 40]
        print(
            p,
            v,
            j,
            c[0]["tps"],
            "n",
            len(c),
            len(slow),
            "max",
            round(max(x["ms"] for x in c), 1),
            "meds",
            *[
                round(median(x[k] for x in c), 2)
                for k in ["ms", "gpu", "queued", "empty", "cpu"]
            ],
            "totals",
            *[sum(x[k] for x in c) for k in ["gc", "major", "input"]],
        )
        if slow:
            print(
                "slow means",
                *[
                    round(sum(x[k] for x in slow) / len(slow), 2)
                    for k in "ms gpu queued empty cpu proc major minor backbone head".split()
                ],
            )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        data = list(load(tag))
        summary(data)
        with (root / (tag + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
