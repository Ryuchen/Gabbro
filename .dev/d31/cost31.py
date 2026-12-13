"""Estimate per-depth cost from local time ratios and recent verification outcomes."""

from collections import deque
from contextlib import contextmanager
from statistics import median
from unittest.mock import patch

import runtime27
from runtime27 import Refresh, install27


class Cost(Refresh):
    profile = (16.31, 22.97, 31.14, 38.02)

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.ratios = deque(maxlen=13)
        self.local = [deque(maxlen=7) for _ in self.profile]
        self.scale = 1.0
        self.outcome = [deque(maxlen=12) for _ in self.profile]
        if self.max_depth == 3:
            self._warmup = [3, 1, 0]

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        if self.max_depth == 3 and 0 <= used <= 3:
            if time_sample and cycle_ms > 0:
                self.ratios.append(cycle_ms / self.profile[used])
                self.scale = median(self.ratios)
                self.local[used].append(cycle_ms)
            if used:
                self.outcome[used].append(accepted + 1)
        super().observe(used, accepted, cycle_ms, time_sample)

    def _t_est(self, d):
        if self.max_depth != 3:
            return super()._t_est(d)
        prior = self.profile[d] * self.scale
        samples = self.local[d]
        if len(samples) < 3:
            return prior
        return (prior + 2 * median(samples)) / 3

    def _score(self, d):
        score = super()._score(d)
        if self.max_depth != 3 or not d:
            return score
        obs = self.outcome[d]
        if len(obs) < 3:
            return score
        return (8 * score + sum(obs) / self._t_est(d)) / (8 + len(obs))


@contextmanager
def control(mode, events=None):
    cls = Cost if mode in ("cost", "combo", "all") else Refresh
    with (
        patch.object(runtime27, "Refresh", cls),
        install27("refresh", events) as counts,
    ):
        yield counts
