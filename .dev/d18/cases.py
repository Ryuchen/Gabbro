import asyncio
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__" and sys.argv[1] == "stock":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d17/base"))
from core import OUT, D
from engine import Trace, _run_single_test, ids, session

import omlx
from omlx.eval.mmlu import MMLUBenchmark


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def read(name):
    return list(
        map(
            json.loads, (D / "results/d17" / (name + ".jsonl")).read_text().splitlines()
        )
    )


async def questions():
    b = MMLUBenchmark()
    pool = await b.load_dataset()
    return {f"mmlu{i}": b.format_prompt(pool[i - 1]) for i in [3317, 3377]}


async def qa(e, messages):
    original = e._engine.generate
    emitted = []

    async def get(*args, **kwargs):
        r = await original(*args, **kwargs)
        emitted.extend(r.output_token_ids)
        return r

    with patch.object(e._engine, "generate", get):
        r = await e.chat(
            messages=messages,
            temperature=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            max_tokens=128,
            chat_template_kwargs={"enable_thinking": False},
            skip_cache_store=True,
        )
    assert not r.cached_tokens and emitted
    return dict(
        ids=emitted,
        n=r.prompt_tokens,
        sha=digest(r.text),
        completion=r.completion_tokens,
        prompt=digest(messages),
    )


async def runall(tag):
    stock = tag == "stock"
    print(omlx.__file__)
    assert (D / "d17/base" if stock else D.parent) / "omlx" == Path(
        omlx.__file__
    ).parent
    prior = read("stockextra-long" if stock else "current-long") + read(tag + "-speed")
    hashes = {r["prompt"]: r["sha"] for r in prior}
    async with session(stock) as (e, native):
        with (OUT / (tag + ".jsonl")).open("x") as f:

            def save(case, r):
                same = hashes[r["prompt"]] == r["sha"]
                print(case, same, r["n"], len(r["ids"]), r["ids"][:4])
                print(json.dumps(dict(**r, case=case, match=same)), file=f, flush=True)

            for name, m in (await questions()).items():
                if native:
                    native.select(e, "one")
                save(name, await qa(e, m))
            for j in (1, 2, 3):
                for profile in ("code_python", "novel_en"):
                    if native:
                        native.select(e, "one")
                    p = ids(e, 4096, profile, j)
                    t = Trace(e)
                    r = await _run_single_test(t, p, 128, len(p))
                    assert not r["cached_tokens"] and len(t.ids) == 128
                    save(
                        profile + str(j),
                        dict(
                            ids=t.ids,
                            n=len(p),
                            sha=digest(t.last.text),
                            prompt=digest(p),
                        ),
                    )


if __name__ == "__main__":
    asyncio.run(runall(sys.argv[1]))
