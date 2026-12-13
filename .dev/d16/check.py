import json
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1] / "results/d16"
for file, nt in [("run", 3), ("longer", 4)]:
    rows = [
        json.loads(line) for line in (d / (file + ".jsonl")).read_text().splitlines()
    ]
    assert len(rows) == 2 * nt
    base = rows[:nt]
    new = rows[nt:]
    for i, (baseline, r) in enumerate(zip(base, new, strict=True)):
        assert (
            baseline["mode"] == "base"
            and r["mode"] == "int"
            and baseline["trial"] == r["trial"] == i
        )
        assert baseline["n"] == r["n"] and baseline["completion"] == r["completion"]
        assert not r["unused"] and r["stats"]["fp32_preserved"] == 30 * r["completion"]
        assert len(r["sizes"]) == r["completion"] and min(r["sizes"]) > 0
        if r["n"] == 1024:
            assert (
                baseline["profile"]["gdn"]["cpu_matmul_ns"] > 0
                and baseline["profile"]["gdn"]["operations"] == 30
            )
            assert (
                r["stats"]["cpu_sdot"]
                == r["stats"]["ane_z"]
                == r["profile"]["mlp"]["operations"]
                == 30
            )
            assert r["profile"]["mlp"]["ane0_eval_ns"] > 0
        if i and file == "run":
            assert (
                baseline["ids"] == r["ids"]
                and r["text"].split("<|im_end|>")[0] == r["secret"]
            )
        match = next(
            (
                k
                for k, (a, b) in enumerate(zip(baseline["ids"], r["ids"], strict=True))
                if a != b
            ),
            len(baseline["ids"]),
        )
        print(file, i, "matching prefix", match, "tokens", r["completion"])
    if file == "longer":
        for sample in [base, new]:
            print(
                sample[0]["mode"],
                [round(r["decode"], 3) for r in sample[1:]],
                median(r["decode"] for r in sample[1:]),
            )
