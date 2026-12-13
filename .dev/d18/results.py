import csv
import json
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parents[1] / "results/d18"
NAME = "M1-Max-oMLX-D18"


def read(name):
    return [json.loads(v) for v in (OUT / (name + ".jsonl")).read_text().splitlines()]


def export(kind, rows):
    with (OUT / f"{NAME}-{kind}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def diff(a, b):
    return next(
        (i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y),
        None if len(a) == len(b) else min(len(a), len(b)) + 1,
    )


def pairing():
    data = {n: {i["case"]: i for i in read(n)} for n in ("stock", "current", "gate")}
    checked = {
        r["case"]: r
        for n in ("ablate", "verify")
        for r in read(n)
        if r["mode"] == "checked"
    }
    assert len(checked) == len(data["stock"]) == 8
    rows = []
    for case, a in data["stock"].items():
        b = data["current"][case]
        c = data["gate"][case]
        d = checked[case]
        assert a["prompt"] == b["prompt"] and a["match"] and b["match"]
        assert d["ids"] == a["ids"] and d["changed"] == dict.fromkeys("qzba", 30)
        pos = diff(a["ids"], b["ids"])
        assert pos
        rows.append(
            dict(
                case=case,
                input_tokens=a["n"],
                first_different_token=pos,
                stock_id=a["ids"][pos - 1],
                tri_id=b["ids"][pos - 1],
                z_only_first=diff(a["ids"], c["ids"]),
                checked_first=diff(a["ids"], d["ids"]),
                checked_matches=len(d["ids"]),
                stock_len=len(a["ids"]),
                tri_len=len(b["ids"]),
                input_sha=a["prompt"],
            )
        )
    export("tokens", rows)
    for r in rows:
        print(*list(r.values())[:7])
    for n, vals in (("gate", data["gate"].values()), ("checked", checked.values())):
        print(
            n,
            "identical",
            sum(r["ids"] == data["stock"][r["case"]]["ids"] for r in vals),
            "TTFT",
            median(r["ttft_ms"] for r in vals if "ttft_ms" in r),
        )
    for r in read("ablate"):
        if r["mode"] in ("gpu", "audit"):
            assert (
                r["ids"]
                == data["stock" if r["mode"] == "gpu" else "current"][r["case"]]["ids"]
            )


def layers():
    rows = []
    for case in ("mmlu3317", "mmlu3377"):
        a = json.loads((OUT / (case + "-layers.json")).read_text())
        assert [i["layer"] for i in a] == list(range(40))
        assert sum("cpu" in r for r in a) == 30
        for r in a:
            for k in (
                "hidden",
                "last",
                "cpu",
                "gpu",
                "ane",
                "tail_q",
                "tail_z",
                "gate_b",
                "gate_a",
            ):
                if k not in r:
                    continue
                m = r[k]
                rows.append(
                    dict(
                        case=case,
                        layer=r["layer"],
                        kind=r["kind"],
                        part=k,
                        **m,
                        relative_rms=m["rms"] / m["ref_rms"] if m["ref_rms"] else None,
                    )
                )
    export("layers", rows)


def mtp():
    data = [r for r in read("mtp") if r["trial"]]
    assert len(data) == 18
    table = []
    for r in data:
        assert len(r["ids"]) == 128
        a = next(
            x
            for x in data
            if x["trial"] == r["trial"]
            and x["mode"] == "one"
            and x["profile"] == r["profile"]
        )
        table.append(
            {
                **{
                    k: r[k]
                    for k in ("profile", "mode", "trial", "gen_tps", "ttft_ms", "cpp")
                },
                **{"depth_" + k: r["depths"].get(k, 0) for k in "012"},
                "first_vs_one": diff(a["ids"], r["ids"]),
            }
        )
    export("mtp", table)
    for p in ("code_python", "novel_en"):
        for mode in ("one", "two", "auto"):
            sub = [i for i in table if i["profile"] == p and i["mode"] == mode]
            print(
                p,
                mode,
                median(i["gen_tps"] for i in sub),
                [i["first_vs_one"] for i in sub],
            )


def pipeline():
    table = []
    for tag in ("pipeline", "extended"):
        data = read(tag)
        for k in dict.fromkeys((i["length"], i["mode"]) for i in data):
            sub = [i for i in data if (i["length"], i["mode"]) == k]
            times = [r["ms"] for r in sub if r["trial"]]
            assert len(times) == (5 if tag == "pipeline" else 10)
            summary = dict(
                run=tag,
                rows=k[0],
                mode=k[1],
                trials=len(times),
                median_ms=median(times),
                min_ms=min(times),
                max_ms=max(times),
                **{n + "_rms": sub[0][n]["rms"] for n in ("cpu", "gpu", "ane")},
            )
            print(tag, *k, round(summary["median_ms"], 2))
            table.append(summary)
    export("pipeline", table)


if __name__ == "__main__":
    pairing()
    layers()
    mtp()
    pipeline()
