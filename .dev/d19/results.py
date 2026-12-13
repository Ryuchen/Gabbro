import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1]
out = d / "results/d19"
name = "M1-Max-oMLX-D19"


def records(group):
    path = d / "results" / (group if "/" in group else "d19/" + group)
    return list(map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()))


def position(a, b):
    if a == b:
        return None
    return next(
        (i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) + 1
    )


def analyze():
    rows = []
    groups = defaultdict(list)
    for size, reference, inputs in (
        (
            512,
            "serial",
            ["serial", "d18/mtp", "both", "native", "proposal8192", "proposal16384"],
        ),
        (4096, "serial-long", ["serial-long", "d18/stock", "slice", "final", "tiled"]),
    ):

        def key(r, size=size):
            return r["case"] if size == 4096 else r["profile"] + str(r["trial"])

        refs = {key(r): r for r in records(reference)}
        for src in inputs:
            if src == "tiled" and not (out / "tiled.jsonl").exists():
                continue
            for r in records(src):
                if not r.get("trial", 1):
                    continue
                case = key(r)
                ref = refs[case]
                seq = r["ids"]
                gold = ref["ids"]
                pos = position(gold, seq)
                mode = r.get("variant", r.get("mode", ""))
                profile = "mmlu" if case.startswith("mmlu") else case[:-1]
                assert not r.get("cached_tokens")
                if profile != "mmlu":
                    assert len(seq) == 128
                row = dict(
                    source=src,
                    mode=mode,
                    case=case,
                    prompt_tokens=ref.get("n", ref.get("prompt_tokens")),
                    output_tokens=len(seq),
                    match=pos is None,
                    first_diff=pos,
                    serial_id=gold[pos - 1] if pos and pos <= len(gold) else None,
                    compared_id=seq[pos - 1] if pos and pos <= len(seq) else None,
                )
                for k in (
                    "gen_tps",
                    "ttft_ms",
                    "processing_tps",
                    "ops",
                    "accept",
                    "cycles",
                    "ane_ms",
                ):
                    row[k] = r.get(k)
                rows.append(row)
                groups[src, mode, profile].append(row)
    for label, group in groups.items():

        def med(k, group=group):
            values = [r[k] for r in group if r[k] is not None]
            return round(median(values), 2) if values else None

        accept = sum(r["accept"] or 0 for r in group)
        cycles = sum(r["cycles"] or 0 for r in group)
        print(
            *label,
            [r["first_diff"] or 0 for r in group],
            med("gen_tps"),
            med("ttft_ms"),
            round(accept / cycles, 4) if cycles else "",
        )
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    analyze()
