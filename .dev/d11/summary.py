"""Validate the M1 Max experiment traces and export a request-level CSV."""

import csv
import json
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parents[1]
OUT = D / "results/d11"


def read(name):
    return [
        json.loads(line) for line in (OUT / (name + ".jsonl")).read_text().splitlines()
    ]


def verify():
    data = []
    for tag, nrows in [("pilot", 8), ("fp", 12), ("int", 12), ("final", 16)]:
        rows = read(tag)
        assert len(rows) == nrows
        for r in rows:
            mode = r["mode"]
            n = r["n"]
            calls = r["counts"]
            nblocks = sum(chunk // r["tile"] for chunk in r["chunks"])
            assert n == r["prompt_tokens"] == sum(r["chunks"]) + 1
            assert r["cached_tokens"] == 0 and r["completion_tokens"] == 16
            assert (
                r["status"]["gdn_layers"] == 30 and not r["status"]["dual_ane_layers"]
            )
            expected = 30 * nblocks if mode in ("both", "gdn", "fused") else 0
            assert calls["gdn"]["operations"] == expected
            assert bool(calls["mlp"]["operations"]) == (mode in ("both", "shared"))
            for part in calls.values():
                if part["operations"]:
                    assert part["ane0_eval_ns"] > 0 and part["gpu_qmm_ns"] > 0
                    assert not part["ane1_eval_ns"] and not part["cpu_matmul_ns"]
            if mode == "fused":
                assert r["fused_layers"] > 0
            base = next(
                q
                for q in rows
                if q["n"] == n and q["mode"] == "gpu" and q["trial"] == r["trial"]
            )
            g = calls["gdn"]
            data.append(
                dict(
                    run=tag,
                    mode=mode,
                    n=n,
                    trial=r["trial"],
                    prefill=r["processing_tps"],
                    ttft_ms=r["ttft_ms"],
                    peak_mlx_gib=round(r["peak_memory_bytes"] / 2**30, 3),
                    process_gib=round(r["footprint"] / 2**30, 3),
                    ane_gdn=int(g["operations"]),
                    ane_mlp=int(calls["mlp"]["operations"]),
                    fused_layers=r.get("fused_layers", 0),
                    ane_ms=round(g["ane0_eval_ns"] / 1e6, 3),
                    gpu_ms=round(g["gpu_qmm_ns"] / 1e6, 3),
                    joint_ms=round(g["ane_region_ns"] / 1e6, 3),
                    gpu_last=int(g["gpu_last"]),
                    same_text=r["sha"] == base["sha"],
                    sha=r["sha"],
                )
            )
        for n in sorted({r["n"] for r in rows}):
            for mode in sorted({r["mode"] for r in rows}):
                items = [
                    r
                    for r in data
                    if r["run"] == tag
                    and r["n"] == n
                    and r["mode"] == mode
                    and r["trial"] > 0
                ]
                print(
                    tag,
                    n,
                    mode,
                    [r["prefill"] for r in items],
                    *[
                        round(median(r[k] for r in items), 3)
                        for k in (
                            "prefill",
                            "ttft_ms",
                            "peak_mlx_gib",
                            "process_gib",
                            "ane_ms",
                            "gpu_ms",
                            "joint_ms",
                            "gpu_last",
                        )
                    ],
                    sum(r["same_text"] for r in items),
                )
    with (OUT / "requests.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    for name in ["layers", "layerfp"]:
        records = read(name)
        assert len(records) == (15 if name == "layers" else 3)
        for r in records:
            assert r["profile"]["operations"] == 1 and r["profile"]["ane0_eval_ns"] > 0
            if r["kind"] == "gdn":
                assert all(err == 0 for i, err in enumerate(r["relative_l2"]) if i != 1)
                print(
                    name,
                    r["n"],
                    *[round(median(v), 3) for v in r["times"].values()],
                    r["relative_l2"][1],
                )
    for r in read("draft"):
        assert r["profile"]["ane0_eval_ns"] > 0
        print(
            "draft",
            r["kind"],
            r["rows"],
            *[round(median(v), 2) for v in r["times_us"].values()],
        )
    http = json.loads((OUT / "http.json").read_text())
    assert [r["gdn"]["operations"] for r in http["profiles"]] == [30, 0]
    assert all(r["expected"] == r["actual"].strip() for r in http["data"])
    native = read("../d9/hybrid11")
    assert len(native) == 3
    for r in native:
        assert r["ane_profile"]["gdn"]["operations"] == 30 and r["starts"] == 1
        assert r["completion_tokens"] == 128 and not r["cached_tokens"]
        if r["trial"]:
            assert r["graph"]["reused"] == 29 * len(r["cycles"])
            assert r["graph"]["segments"] == 20 * len(r["cycles"])
            print("hybrid C++", r["gen_tps"], r["processing_tps"], r["sha"][:10])


if __name__ == "__main__":
    verify()
