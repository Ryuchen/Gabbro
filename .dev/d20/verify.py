import csv
import json
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1]
out = d / "results/d20"
name = "M1-Max-oMLX-D20"


def read(file):
    return list(map(json.loads, (out / (file + ".jsonl")).read_text().splitlines()))


def verify():
    ref = {(r["profile"], r["trial"]): r["ids"] for r in read("../d19/serial")}
    buffers = {
        int(r["step"]): r["buffers"]
        for r in csv.DictReader((out / "decode.csv").read_text().splitlines())
    }
    rows = []
    for src, n in (("decode", 24), ("confirm", 18), ("split", 24)):
        data = [r for r in read(src) if r["trial"]]
        assert len(data) == n
        for r in data:
            assert r["ids"] == ref[r["profile"], r["trial"]] and len(r["ids"]) == 128
            assert not r["cached_tokens"] and r["first"] is None
            rows.append(
                dict(
                    **r,
                    run=src,
                    buffers=buffers[r["step"]] if src == "decode" else None,
                )
            )
        for prof in ("code_python", "novel_en"):
            rates = {
                m: [
                    r["gen_tps"]
                    for r in data
                    if r["profile"] == prof and r["mode"] == m
                ]
                for m in sorted({r["mode"] for r in data})
            }
            print(src, prof)
            for m, vs in rates.items():
                assert len(vs) == 3
                print(
                    m,
                    vs,
                    median(vs),
                    round(100 * (median(vs) / median(rates["base"]) - 1), 2),
                    sum(x > y for x, y in zip(vs, rates["base"])),
                )
    for src in ("long", "long-repeat"):
        data = [r for r in read(src) if r["trial"]]
        for r in data:
            group = [
                s
                for s in data
                if (s["profile"], s["prompt_tokens"])
                == (r["profile"], r["prompt_tokens"])
            ]
            narrow = min(group, key=lambda s: s["step"])
            assert len(r["ids"]) == len(narrow["ids"]) == 32
            r["first"] = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(narrow["ids"], r["ids"]), 1)
                    if a != b
                ),
                None,
            )
            assert r["first"] == (
                15 if r["profile"] == "novel_en" and r["step"] == 16384 else None
            )
            if src == "long-repeat":
                assert r["ids"] == next(
                    s["ids"]
                    for s in read("long")
                    if (s["profile"], s["prompt_tokens"], s["step"])
                    == (r["profile"], r["prompt_tokens"], r["step"])
                )
            rows.append(dict(**r, run=src, mode="fixed1"))
    with (out / (name + ".csv")).open("w", newline="") as f:
        keys = [
            "run",
            "profile",
            "trial",
            "mode",
            "prompt_tokens",
            "completion_tokens",
            "step",
            "chunks",
            "ttft_ms",
            "processing_tps",
            "gen_tps",
            "peak_memory_bytes",
            "buffers",
            "first",
        ]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    sweep = json.loads((out / "sweep.json").read_text())
    assert [
        sweep[k][:2]
        for k in ("stocksoftplus", "stockreplay", "nativesoftplus", "nativereplay")
    ] == [[65280, v] for v in (1, 41, 0, 0)]
    replay = json.loads((out / "replay.json").read_text())
    for k in ("scale", "row", "p8", "p16", "p32"):
        assert sum(v[k]["size"] for v in replay.values()) == 245760
        assert all(
            v[k]["mismatch"] == 0 and len(v[k]["us"]) == 9 for v in replay.values()
        )
        print(
            k,
            [
                round(
                    100
                    * (
                        median(
                            median(v[k]["us"]) / median(v["base"]["us"])
                            for n, v in replay.items()
                            if n.endswith(width)
                        )
                        - 1
                    ),
                    2,
                )
                for width in "23"
            ],
        )


if __name__ == "__main__":
    verify()
