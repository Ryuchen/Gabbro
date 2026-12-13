import json
from pathlib import Path

from core import D
from engine import Trace, _run_single_test, ids

out = D / "results/d20"
assert Path.home() == D / "home"


def save(f, r):
    print(json.dumps(r, allow_nan=False), file=f, flush=True)


async def measure(e, profile, j, size, limit):
    p = ids(e, size, profile, j)
    t = Trace(e)
    r = await _run_single_test(t, p, limit, size)
    assert r["cached_tokens"] == 0 and len(t.ids) == limit
    return dict(
        **r, profile=profile, trial=j, ids=t.ids, chunks=t.last.benchmark_prefill_chunks
    )
