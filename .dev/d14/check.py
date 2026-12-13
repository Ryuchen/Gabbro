import csv
import json
import sys
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1] / "results/d14"
rows = list(map(json.loads, (d / (sys.argv[1] + ".jsonl")).read_text().splitlines()))
assert len(rows) == 24
for m in ["serial", "lookahead", "batch", "submit", "mtp1", "mtp2"]:
    group = [r for r in rows if r["mode"] == m]
    assert [r["trial"] for r in group] == [0, 1, 2, 3]
    assert all(
        r["cached_tokens"] == 0
        and r["counts"]["operations"] == r["calls"]
        and all(
            r["counts"][k] > 0 for k in ("cpu_matmul_ns", "gpu_qmm_ns", "ane0_eval_ns")
        )
        for r in group
    )
    s = group[1:]
    print(
        m,
        [r["gen_tps" if m.startswith("mtp") else "processing_tps"] for r in s],
        {
            k: round(median(r[k] for r in s), 2)
            for k in ("processing_tps", "gen_tps", "ttft_ms", "peak_memory_bytes")
        },
        {r["sha"][:9] for r in s},
    )
for modes in (("serial", "lookahead"), ("batch", "submit"), ("mtp1", "mtp2")):
    print(
        modes, len({r["sha"] for r in rows if r["trial"] and r["mode"] in modes}) == 1
    )
qos = list(csv.DictReader((d / "qos.csv").open()))
for qos_id in ("9", "17", "25"):
    times = [float(r["us_per_projection"]) for r in qos if r["qos"] == qos_id]
    assert len(times) == 15
    print("qos", qos_id, round(median(times), 2))
for tag in ["cpu", "second"]:
    results = json.loads((d / (tag + ".json")).read_text())
    for k, item in results.items():
        assert len(item["wall"]) == len(item["cpu"]) == 15 and item["delta"] == 0
        print(tag, k, *(round(median(item[t]), 3) for t in ("wall", "cpu")))
