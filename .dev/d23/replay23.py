from contextlib import contextmanager
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx


@contextmanager
def replay(fast):
    old = fast.sparse_gqa_attention
    seen = []
    records = []

    def run(*args, **kw):
        seen.append((args[0].shape[2], args[5]))
        if len(seen) not in (1, 2, 11, 12, 23, 24, 39, 40):
            return old(*args, **kw)
        assert kw == dict(key_tile=64, dimension_tile=64)
        mx.eval(*args[:4])

        def apply(k):
            return old(*args, **dict(kw, key_tile=k))

        ref = apply(64)
        y = apply(65)
        assert mx.array_equal(ref.view(mx.uint8), y.view(mx.uint8)).item()
        t = {64: [], 65: []}
        for i in range(4):
            for k in (64, 65) if i % 2 == 0 else (65, 64):
                start = perf_counter()
                y = apply(k)
                mx.eval(y)
                t[k].append(1000 * (perf_counter() - start))
        records.append(dict(call=len(seen), q=seen[-1][0], offset=seen[-1][1], times=t))
        print("QSA", len(seen), seen[-1], *(round(median(v), 2) for v in t.values()))
        return ref

    with patch.object(fast, "sparse_gqa_attention", run):
        yield records
    assert len(records) == 8 and len(seen) == 44
