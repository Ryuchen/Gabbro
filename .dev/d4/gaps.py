from stats import *


def classify(k):
    for key, name in [
        ("moe_router_gemv", "Router"),
        ("moe_router_softmax", "TopK"),
        ("moe_gate_up_window", "Gate/Up"),
        ("moe_down_combine_window", "Down"),
    ]:
        if key in k:
            return name
    return "other"


def isolate():
    for r, data in load("d4detail"):
        samples = defaultdict(list)
        for t, e, c, label in data:
            if t >= r["first"] and e <= r["last"] and label and "|" not in label:
                samples[classify(label)].append(1e6 * (e - t))
        print(
            r["mode"],
            len(r["cycles"]),
            {k: [len(v), round(median(v), 2)] for k, v in samples.items()},
        )


def gapstats(r, data):
    start, end = r["first"], r["last"]
    gaps = defaultdict(list)
    prev = start
    for s, e, c, lab in data:
        if e <= start or s >= end:
            continue
        if s > prev:
            k = lab.split("|")[0]
            cat = (
                k
                if k in ["v_copyfloat32bfloat16", "gather_frontfloat16_uint32_int_2"]
                else "other"
            )
            gaps[cat].append((s - prev, min(s, max(c, prev)) - prev))
        prev = max(prev, e)
    return gaps


if __name__ == "__main__":
    isolate()
    for r, data in load("d4opdefault"):
        gaps = gapstats(r, data)
        print(
            r["mode"],
            len(r["cycles"]),
            {
                k: [
                    len(v),
                    round(1e3 * sum(t for t, c in v), 2),
                    round(1e3 * sum(c for t, c in v), 2),
                ]
                for k, v in gaps.items()
            },
        )
