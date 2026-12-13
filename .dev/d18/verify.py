import asyncio
import json
from collections import Counter

from audit import Layers
from cases import digest, qa, questions
from core import OUT
from engine import Trace, _run_single_test, first, ids, session


async def main():
    before = {
        r["case"]: r
        for r in map(json.loads, (OUT / "stock.jsonl").read_text().splitlines())
    }
    async with session() as (e, native):
        layers = Layers(e, native)
        with (OUT / "verify.jsonl").open("x") as f:
            for case, m in (await questions()).items():
                native.select(e, "one")
                with layers.use("gates_only"):
                    r = await qa(e, m)
                print(case, "gates_only", r["ids"][:3], len(r["ids"]))
                print(
                    json.dumps(dict(**r, case=case, mode="gates_only")),
                    file=f,
                    flush=True,
                )
            for profile in ("code_python", "novel_en"):
                for j in (1, 2, 3):
                    name = profile + str(j)
                    native.select(e, "one")
                    p = ids(e, 4096, profile, j)
                    assert digest(p) == before[name]["prompt"]
                    t = Trace(e)
                    with layers.use("checked"):
                        r = await _run_single_test(t, p, 128, len(p))
                    assert not r["cached_tokens"] and len(t.ids) == 128
                    changed = Counter(k for k, ok in layers.checks if not ok.item())
                    pos = first(before[name]["ids"], t.ids)
                    print(name, changed, pos, r["ttft_ms"], r["gen_tps"])
                    print(
                        json.dumps(
                            dict(
                                **r,
                                case=name,
                                mode="checked",
                                ids=t.ids,
                                first=pos,
                                changed=changed,
                            )
                        ),
                        file=f,
                        flush=True,
                    )


if __name__ == "__main__":
    asyncio.run(main())
