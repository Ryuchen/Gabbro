import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "results/gpu"


def load(tag):
    rows = {
        r["serial"]: r
        for r in map(json.loads, (out / (tag + ".jsonl")).read_text().splitlines())
        if r["trial"]
    }
    buffers = defaultdict(list)
    for line in (out / (tag + ".tsv")).open():
        key, c, s, e, labels = line.rstrip("\n").split("\t")
        if int(key) in rows:
            buffers[int(key)].append((float(s), float(e), float(c), labels))
    return [(v, sorted(buffers[k])) for k, v in rows.items()]


def period(data, start, end):
    active = idle = queue = 0
    prev = start
    calls = Counter()
    durations = Counter()
    n = 0
    for s, e, c, labels in data:
        if e <= start or s >= end:
            continue
        s = max(s, start)
        e = min(e, end)
        if s > prev:
            idle += s - prev
            queue += min(s, max(c, prev)) - prev
        active += max(0, e - max(s, prev))
        prev = max(prev, e)
        if labels:
            n += 1
            calls.update(labels.split("|"))
            durations[labels if "|" not in labels else "multi"] += (e - s) * 1000
    duration = end - start
    return (
        dict(
            ms=round(duration * 1000, 3),
            busy=round(100 * active / duration, 2),
            gap_ms=round((duration - active) * 1000, 3),
            precommit_ms=round(queue * 1000, 3),
            buffers=n,
            bindings=calls.total(),
            unknown=calls["?"],
        ),
        calls,
        durations,
    )


def report(tag):
    for r, data in load(tag):
        print(r["profile"], r["mode"], r["trial"], r["gen_tps"])
        for part, left, right in [
            ("prefill", "start", "first"),
            ("decode", "first", "last"),
        ]:
            summary, calls, durations = period(data, r[left], r[right])
            print(part, summary)
            if (
                tag == "isolate"
                and part == "decode"
                or r["serial"] == 2
                and part == "decode"
            ):
                print("freq", [(k[:82], v) for k, v in calls.most_common(10)])
                print(
                    "ms", [(k[:94], round(v, 1)) for k, v in durations.most_common(14)]
                )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        report(tag)
