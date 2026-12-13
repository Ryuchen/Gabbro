from pathlib import Path
import sys
import json
from statistics import median
from collections import defaultdict, Counter
import csv

D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D / "gpu"))
from analyze import period, load as raw_load
import gzip


def load(tag):
    root = D / "results/gpu"
    gz = root / (tag + ".tsv.gz")
    if not gz.is_file():
        return raw_load(tag)
    rows = {
        r["serial"]: r
        for r in map(json.loads, (root / (tag + ".jsonl")).open())
        if r["trial"]
    }
    buffers = defaultdict(list)
    with gzip.open(gz, "rt") as f:
        for line in f:
            k, c, s, e, labels = line.rstrip("\n").split("\t")
            if int(k) in rows:
                buffers[int(k)].append((float(s), float(e), float(c), labels))
    return [(v, sorted(buffers[k])) for k, v in rows.items()]


def normal():
    output = []
    for tag in ["d4normal", "d4op16", "d4op64", "d4op128", "d4opdefault"]:
        if not (D / "results/gpu" / (tag + ".jsonl")).exists():
            continue
        for r, data in load(tag):
            s, call, dt = period(data, r["first"], r["last"])
            assert r["cached_tokens"] == 0
            d = dict(
                tag=tag,
                mode=r["mode"],
                trial=r["trial"],
                sha=r["sha"],
                prompt=r["prompt_sha"],
                gen_tps=r["gen_tps"],
                tpot_ms=r["tpot_ms"],
                ttft_ms=r["ttft_ms"],
                peak=round(r["peak_memory_bytes"] / 2**30, 3),
                **s,
            )
            output.append(d)
    return output


def group(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def summary(rows, keys, metrics):
    for k, data in group(rows, keys).items():
        print(
            *k,
            *[round(median([r[m] for r in data]), 2) for m in metrics],
            [r["gen_tps"] for r in data],
            dict(Counter(r["sha"][:7] for r in data)),
        )


def cases(tag):
    return [
        r
        for r in map(json.loads, (D / "results/d4" / (tag + ".jsonl")).open())
        if r["trial"]
    ]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        rows = normal()
        summary(
            rows,
            ["tag", "mode"],
            ["gen_tps", "tpot_ms", "ttft_ms", "buffers", "busy", "peak"],
        )
        with (D / "results/d4" / "buffer.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for tag in sys.argv[1:]:
        summary(cases(tag), ["profile", "variant"], ["gen_tps", "tpot_ms", "ttft_ms"])
