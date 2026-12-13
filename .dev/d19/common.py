import json
from pathlib import Path

from core import D
from engine import first, ids

OUT = D / "results/d19"
assert Path.home() == D / "home"


def load(name, folder="d18"):
    return list(
        map(
            json.loads,
            (D / "results" / folder / f"{name}.jsonl").read_text().splitlines(),
        )
    )


def baseline():
    return {
        (r["profile"], r["trial"]): r["ids"]
        for r in load("mtp")
        if r["trial"] and r["mode"] == "one"
    }


def save(f, r):
    print(json.dumps(r, allow_nan=False), file=f, flush=True)


async def sweep(e, native, run, modes):
    refs = baseline()
    for trial in range(4):
        for profile in ["code_python", "novel_en"] if trial else ["code_python"]:
            p = ids(e, 512, profile, trial)
            shift = trial % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                r = await run(e, native, p, mode, 128 if trial else 32)
                r.update(profile=profile, trial=trial, variant=mode)
                if trial:
                    r["first"] = first(refs[profile, trial], r["ids"])
                yield r
