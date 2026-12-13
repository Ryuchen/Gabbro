from stats import load, Counter, defaultdict, median


def profile(row, data):
    start, end = row["first"], row["last"]
    gaps = defaultdict(list)
    prev = start
    for s, e, c, lab in data:
        if e <= start or s >= end:
            continue
        if s > prev and c > prev:
            k = lab.split("|")[0]
            key = {
                "v_copyfloat32bfloat16": "bf16",
                "gather_frontfloat16_uint32_int_2": "gather",
            }.get(k, "other")
            gaps[key].append((prev, min(s, c)))
        prev = max(prev, e)
    by = {}
    for key, spans in gaps.items():
        total = 0
        overlap = Counter()
        for a, b in spans:
            total += 1e3 * (b - a)
            for name, left, right in row["events"]:
                if left < b and right > a:
                    overlap[name] += 1e3 * (min(right, b) - max(left, a))
        by[key] = dict(
            total=round(total, 2), **{k: round(v, 2) for k, v in overlap.most_common()}
        )
    return by


if __name__ == "__main__":
    for r, data in load("d4time"):
        print(r["mode"], r["gen_tps"], r["sha"][:8], profile(r, data))
