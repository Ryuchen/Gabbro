import json
from collections import Counter
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "results/d23"


def rows(tag):
    return [json.loads(s) for s in (out / (tag + ".jsonl")).read_text().splitlines()]


def coverage(times, start, end):
    last = start
    total = 0
    for a, b, *_ in times:
        total += max(0, min(end, b) - max(last, a))
        last = max(last, b)
    return 1000 * total


def group(name):
    for k, n in [
        ("qwen4_qsa_sparse", "qsa"),
        ("deepseek_affine_gather", "moe"),
        ("qwen4_qsa", "index"),
        ("qwen35_q", "qmm_custom"),
        ("affine_qmm", "qmm_mlx"),
        ("custom_kernel_omlx_gdn", "gdn"),
        ("custom_kernel_omlx_qwen4_hc", "hc"),
    ]:
        if name.startswith(k):
            return n
    return "other"


def analyze(tag):
    for row in rows(tag):
        start, end = row["start"], row["first"]
        intervals = []
        with (out / (tag + ".tsv")).open() as f:
            for line in f:
                k, _, a, b, name = line.rstrip("\n").split("\t", 4)
                a, b = max(float(a), start), min(float(b), end)
                if int(k) == row["serial"] and a < b:
                    intervals.append((a, b, name))
        intervals.sort()
        ple = [(a, b) for k, a, b, n in row["times"] if k == "ple_host"]
        busy = coverage(intervals, start, end)
        ple_total = sum((b - a) * 1000 for a, b in ple)
        ple_overlap = sum(coverage(intervals, a, b) for a, b in ple)
        groups = Counter()
        for a, b, n in intervals:
            groups[group(n) if "|" not in n else "multi"] += (b - a) * 1000
        result = dict(
            tag=tag,
            profile=row["profile"],
            ttft_ms=row["ttft_ms"],
            buffers=len(intervals),
            busy=busy,
            ple_ms=ple_total,
            ple_overlap=ple_overlap,
            ple_no_gpu=ple_total - ple_overlap,
            sum_ms=sum(groups.values()),
            groups=groups if tag == "detail" else {},
        )
        print(
            tag,
            row["profile"],
            *[round(result[k], 2) for k in ("busy", "ple_no_gpu", "sum_ms")],
            {k: round(v) for k, v in result["groups"].items()},
        )
        yield result


if __name__ == "__main__":
    data = [r for tag in ("native", "detail") for r in analyze(tag)]
    (out / "stats.json").write_text(json.dumps(data, indent=2))
