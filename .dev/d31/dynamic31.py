"""Request-local vocabulary for greedy MTP, validated by the original target."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx
from head30 import Slice, active, bg, extra_ids, install_head, supported


class HistoryHead(Slice):
    def __init__(self, head, n, history):
        self.n = n
        self.prefix = tuple(x[:n] for x in (head.weight, head.scales, head.biases))
        extra = extra_ids(history, n)
        self.count = len(extra)
        self.extra = None
        if extra:
            extra += [extra[-1]] * (-len(extra) % 8)
            self.ids = mx.array(extra, dtype=mx.uint32)
            self.extra = bg._head_rows(head, self.ids)


class Budget:
    def __init__(self):
        self.previous = (0, 0)
        self.credit = 0
        self.rows = {}
        self.last = 0

    def choose(self, stats):
        a, b = self.previous
        if stats.rejects > b:
            self.credit = max(-4, self.credit - 3)
        elif stats.accepts > a:
            self.credit = min(12, self.credit + stats.accepts - a)
        self.previous = (stats.accepts, stats.rejects)
        if self.credit >= 8:
            return 32768
        return 65536 if self.credit >= 0 else 98304

    def projection(self, head, history, n, counts):
        if len(history) - self.last >= 32:
            self.rows.clear()
            self.last = len(history)
        if n not in self.rows:
            self.rows[n] = HistoryHead(head, n, history)
            counts["builds"] += 1
        return self.rows[n]


class Reuse(Budget):
    def choose(self, stats):
        super().choose(stats)
        if self.credit <= -3:
            return 0
        return 65536 if self.credit >= 6 else 81920

    def projection(self, head, history, n, counts):
        if len(history) - self.last >= 32:
            recent = history[self.last :]
            for prefix in list(self.rows):
                if any(isinstance(i, int) and prefix <= i < 248320 for i in recent):
                    self.rows.pop(prefix)
            self.last = len(history)
        return super().projection(head, history, n, counts)


@contextmanager
def vocab(mode):
    if mode in ("base", "guard"):
        with install_head(mode) as stats:
            yield stats
        return
    assert mx.device_info()["device_name"] == "Apple M1 Max"
    stats = Counter()
    orig = bg._chain_next_drafts
    greedy = bg._CoarseDraftHead.greedy_token

    def chain(batch, state, *args, **kw):
        if not hasattr(state, "_d31_budget"):
            state._d31_budget = Budget() if mode == "dynamic" else Reuse()
        budget = state._d31_budget
        n = budget.choose(state.stats)
        tok = active.set((budget, batch.tokens[0], n))
        try:
            return orig(batch, state, *args, **kw)
        finally:
            active.reset(tok)

    def predict(self, h):
        head = self.lang.lm_head
        scope = active.get()
        if scope is None or not scope[-1] or not supported(head, h):
            stats["fallback"] += 1
            return greedy(self, h)
        budget, history, n = scope
        subset = budget.projection(head, history, n, stats)
        stats["calls"] += 1
        stats[str(n)] += 1
        stats["extra"] = max(stats["extra"], subset.count)
        return subset.predict(h)

    with (
        patch.object(bg, "_chain_next_drafts", chain),
        patch.object(bg._CoarseDraftHead, "greedy_token", predict),
    ):
        yield stats
