"""Check outputs and graph execution before comparing performance."""

import csv
import json
import sys
from pathlib import Path
from statistics import median


def summarize(path, final=False):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    stats = []
    seen = {}
    triple = any(r["mode"] == "audit_all" for r in data)
    modes = ["gdn", "all"] if triple else ["plain", "native", "gdn", "combo"]
    profiles = ["code_python", "novel_en"]
    for row in data:
        profile, mode, j = row["profile"], row["mode"], row["trial"]
        cycles = row["cycles"]
        graph = row["graph"]
        if mode in ("audit_all", "audit_tuned", "audit_q3"):
            assert graph["router_calls"] == 40 * len(cycles)
            assert graph["equal"] == 23 * len(cycles)
            assert graph["hc_checked"] >= 158 * len(cycles)
            assert graph["hc_active"] and graph["hc_up_calls"] > 0
            print(profile, mode, graph)
            continue
        if mode == "routing":
            assert graph["router_calls"] == 40 * len(cycles)
            print(profile, mode, graph)
            continue
        if mode == "audit":
            assert graph["equal"] == 23 * len(cycles)
            print(profile, "audit", graph)
            continue
        key = (profile, row["completion_tokens"])
        trace = (row["sha"], [c[2] for c in cycles], row.get("reason"))
        assert seen.setdefault(key, trace) == trace, (key, j, mode)
        assert graph["hc_active"] == (mode in ["fused", "combo", "all", "tuned", "q3"])
        if j == 0:
            continue
        n = len(cycles)
        if j > 0:
            assert row["cached_tokens"] == 0
            assert sum(len(c[2]) for c in cycles) + 2 == row["completion_tokens"]
            is_native = mode in ["native", "gdn", "combo", "moe", "all", "tuned", "q3"]
            assert row["starts"] == int(is_native)
            if is_native:
                assert graph["reused"] == 29 * n and graph["segments"] == 20 * n
                if mode != "native":
                    assert graph["fused"] == n
                if mode in ("all", "tuned", "q3"):
                    assert graph["router_calls"] == n and graph["hc_up_calls"] > 0
                    assert graph["plans"] == 49
        else:
            print(
                profile,
                mode,
                row["completion_tokens"],
                row["reason"],
                n,
                row["sha"][:10],
            )
        stats.append(
            dict(
                profile=profile,
                mode=mode,
                trial=j,
                output_tokens=row["completion_tokens"],
                cycles=n,
                tps=row.get("gen_tps"),
                wall_ms=round(median(z[0] for z in cycles), 5) if n else None,
                cpu_ms=round(median(z[1] for z in cycles), 5) if n else None,
                slow=sum(z[0] > 40 for z in cycles),
                ttft_ms=row.get("ttft_ms"),
                end_to_end_s=row.get("e2e_latency_s"),
                finish=row.get("reason"),
                sha=row["sha"],
            )
        )
    if final:
        assert len(stats) == 8 * len(modes) + 6 and len(seen) == 5
        assert (
            len([r for r in data if r["mode"] == ("audit_all" if triple else "audit")])
            == 2
        )
        for profile in profiles:
            assert (profile, 192) in seen
    with path.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    for profile in profiles:
        for mode in modes if final else sorted({r["mode"] for r in stats}):
            rows = [r for r in stats if r["profile"] == profile and r["mode"] == mode]
            if final:
                assert [r["trial"] for r in rows] == [1, 2, 3, 4]
            if not rows:
                continue
            print(
                profile,
                mode,
                [r["tps"] for r in rows],
                rows[0]["cycles"],
                *[
                    round(median(r[k] for r in rows), 4)
                    for k in ("tps", "wall_ms", "cpu_ms", "ttft_ms")
                ],
                sum(r["slow"] for r in rows),
            )
    return stats


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), "--final" in sys.argv)
