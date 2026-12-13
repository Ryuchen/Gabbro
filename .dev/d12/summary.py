"""Reconcile GPU call widths with native GDN execution traces."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1] / "results"
out = root / "d12"
modes = {"mixed": "mixed", "fused": "int8", "a8": "int8-a8"}


def rows(name):
    return [json.loads(s) for s in (root / name).read_text().splitlines()]


def verify(row):
    blocks = sum(c // 2048 for c in row["chunks"])
    assert row["cached_tokens"] == 0 and blocks > 0
    assert row["layout"] == dict(
        source={"5": 13, "6": 10, "8": 7}, gpu_q8=30, extra_bytes=368 * 1024**2
    )
    counts = row.get("counts", row.get("ane_profile"))["gdn"]
    assert (
        counts["operations"] == 30 * blocks
        and counts["gpu_qmm_ns"] > 0
        and counts["ane0_eval_ns"] > 0
    )
    widths = row.get("widths", row.get("gpu_bits"))
    expected = row["layout"]["source"] if row["mode"] == "mixed" else {"8": 30}
    assert widths == {k: v * blocks for k, v in expected.items()}
    if "text" in row:
        assert sha256(row["text"].encode()).hexdigest() == row["sha"]
    return dict(
        case="prefill" if "n" in row else "native",
        mode=row.get("ane_precision") or modes[row["mode"]],
        **{
            k: row[k]
            for k in [
                "prompt_tokens",
                "completion_tokens",
                "trial",
                "cached_tokens",
                "processing_tps",
                "ttft_ms",
                "gen_tps",
                "sha",
            ]
        },
        **{f"gpu_q{b}": widths.get(str(b), 0) for b in (5, 6, 8)},
        ane_calls=int(counts["operations"]),
        ane_ms=counts["ane0_eval_ns"] / 1e6,
        gpu_ms=counts["gpu_qmm_ns"] / 1e6,
    )


def main():
    out.mkdir(exist_ok=True)
    data = [
        verify(row)
        for f in ("d11/dual8.jsonl", "d9/dual12w8.jsonl", "d9/dual12.jsonl")
        for row in rows(f)
    ]
    assert len(data) == 24
    for case, n in [("prefill", 2049), ("prefill", 8193), ("native", 2049)]:
        hashes = {}
        for mode in modes.values():
            if case == "native" and mode == "mixed":
                continue
            group = [
                r
                for r in data
                if (r["case"], r["prompt_tokens"], r["mode"]) == (case, n, mode)
            ]
            assert sorted(r["trial"] for r in group) == [0, 1, 2]
            assert all(
                r["completion_tokens"] == (16 if case == "prefill" else 128)
                for r in group
            )
            steady = [r for r in group if r["trial"]]
            hashes[mode] = {r["sha"] for r in steady}
            print(
                case,
                n,
                mode,
                *(
                    round(median(r[k] for r in steady), 3)
                    for k in (
                        "processing_tps",
                        "ttft_ms",
                        "gen_tps",
                        "ane_ms",
                        "gpu_ms",
                    )
                ),
                [h[:9] for h in hashes[mode]],
            )
        if case == "prefill":
            assert hashes["mixed"] == hashes["int8"] and len(hashes["int8"]) == 1
    for mode in ("int8", "int8-a8"):
        http = json.loads((root / f"d11/http-{mode}.json").read_text())
        assert len(http["profiles"]) == len(http["data"]) == 2
        for r, p, ops in zip(http["data"], http["profiles"], (30, 0)):
            assert r["expected"] == r["actual"].strip()
            assert p["mode"] == mode and p["activation_quantized"] == (
                mode == "int8-a8"
            )
            assert p["gdn"]["operations"] == ops and p["gpu_bits"] == (
                {"8": 30} if ops else {}
            )
            print(mode, r["usage"]["prompt_tokens"], ops, r["actual"].strip())
    with (out / "requests.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
