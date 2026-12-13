import json
from pathlib import Path

from bench_resources import coverage

out = Path(__file__).resolve().parents[1] / "results/d24"


def load(tag):
    return [json.loads(s) for s in (out / (tag + ".jsonl")).read_text().splitlines()]


def union(times):
    result = []
    for a, b in sorted(times):
        if result and result[-1][1] >= a:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def summarize(row):
    d = {
        k: row[k]
        for k in (
            "serial",
            "profile",
            "mode",
            "ttft_ms",
            "processing_tps",
            "gen_tps",
            "peak_memory_bytes",
        )
    }
    d.update(row["metrics"])
    d.update(row.get("hot", {}))
    d["calls"] = sum(ev[3] for ev in row["events"] if ev[0] == "io")
    d["planned_bytes"] = sum(ev[4] for ev in row["events"] if ev[0] == "io")
    events = row["events"]
    starts = sorted([x for x in events if x[0] == "assemble"], key=lambda x: x[1])
    for i, (_, a, b, *_) in enumerate(starts, 1):
        d[f"chunk{i}_work_ms"] = (b - a) * 1000
        d[f"chunk{i}_overlap_ms"] = coverage(row["gpu"], a, b)
    d["async_submits"] = sum(
        (row["mode"] == "async" or (len(ev) > 4 and ev[4]))
        for ev in events
        if ev[0] == "submit"
    )
    for key in ("io", "assemble", "gather", "submit"):
        times = union([(a, b) for k, a, b, *_ in row["events"] if k == key])
        d[key + "_ms"] = sum((b - a) * 1000 for a, b in times)
        d[key + "_gpu_ms"] = sum(coverage(row["gpu"], a, b) for a, b in times)
    d["ple_exposed_ms"] = sum(
        d[k + "_ms"] - d[k + "_gpu_ms"] for k in ("submit", "gather")
    )
    d["cpu_s"] = d["user_s"] + d["sys_s"]
    d["gpu_gap_ms"] = (row["first"] - row["start"]) * 1000 - d["gpu_prefill_ms"]
    if d.get("requested"):
        d["hit_pct"] = 100 * d["hits"] / d["requested"]
    return d


if __name__ == "__main__":
    import sys

    for tag in sys.argv[1:]:
        for row in load(tag):
            d = summarize(row)
            print(
                d["mode"],
                d["profile"],
                {
                    k: round(
                        d[k]
                        / (
                            2**20
                            if k
                            in [
                                "disk_read",
                                "planned_bytes",
                                "footprint_peak",
                                "rss_peak",
                            ]
                            else 1
                        ),
                        2,
                    )
                    for k in (
                        "ttft_ms",
                        "cpu_pct",
                        "footprint_peak",
                        "rss_peak",
                        "gpu_prefill_ms",
                        "disk_read",
                        "planned_bytes",
                        "io_ms",
                        "io_gpu_ms",
                        "gather_ms",
                        "gather_gpu_ms",
                    )
                },
            )
