"""Summarize a paired run and reject output mismatches."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(path, final):
    rows = [json.loads(line) for line in path.open()]
    refs = {}
    data = []
    for r in rows:
        mode = r["mode"]
        j = r["trial"]
        if mode == "check":
            print("check", r["profile"], r["graph"])
            continue
        key = (r["profile"], r["completion_tokens"])
        trace = (r["sha"], [z[2] for z in r["cycles"]], r.get("reason"))
        if refs.setdefault(key, trace) != trace:
            raise ValueError(f"path divergence: {key}, {mode} trial {j}")
        if j < 0:
            print(
                "chat",
                key,
                mode,
                r["starts"],
                r["reason"],
                r["parts"],
                max((len(z[2]) for z in r["cycles"]), default=0),
            )
        if not j:
            continue
        c = r["cycles"]
        if j > 0:
            assert r["cached_tokens"] == 0
            assert len([t for z in c for t in z[2]]) + 2 == r["completion_tokens"]
            assert r["starts"] == int(mode == "native")
            if mode != "plain":
                assert r["graph"]["reused"] == 29 * len(c) and r["graph"][
                    "segments"
                ] == 20 * len(c)
        data.append(
            dict(
                profile=r["profile"],
                trial=j,
                mode=mode,
                output_tokens=r["completion_tokens"],
                cycles=len(c),
                starts=r["starts"],
                tps=r.get("gen_tps"),
                ttft_ms=r.get("ttft_ms"),
                decode_s=(r["e2e_latency_s"] - r["ttft_ms"] / 1000) if j > 0 else None,
                wall_ms=round(median(z[0] for z in c), 5) if c else None,
                cpu_ms=round(median(z[1] for z in c), 5) if c else None,
                slow=sum(z[0] > 40 for z in c),
                sha=r["sha"],
                finish=r.get("reason"),
            )
        )
    if final:
        assert len(data) == 30 and len(refs) == 5
    with path.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    for name in ["code_python", "novel_en"]:
        for mode in ["plain", "graph", "native"]:
            g = [r for r in data if r["profile"] == name and r["mode"] == mode]
            if final:
                assert len(g) == 4
            if g:
                print(
                    name,
                    mode,
                    [x["tps"] for x in g],
                    "medians",
                    *[
                        round(median(x[k] for x in g), 3)
                        for k in ["tps", "wall_ms", "cpu_ms", "ttft_ms"]
                    ],
                    "slow",
                    sum(x["slow"] for x in g),
                    "aggregate",
                    round(
                        sum(x["output_tokens"] for x in g)
                        / sum(x["decode_s"] for x in g),
                        2,
                    ),
                )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    summarize(a.path, a.final)
