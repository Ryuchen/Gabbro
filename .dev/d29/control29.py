"""Bound the initial cost of speculative verification after a partial draft."""

from contextlib import contextmanager
from unittest.mock import patch

import runtime27
from runtime27 import Refresh, install27


class Shallow(Refresh):
    budget = 64
    streak = 8
    span = 12
    minimum = 5

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.sampling = None
        self.partial_steps = 0
        self.run = 0
        self.recent_hits = []

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        # Only the initial sweep at max_depth 3 is eligible. A pending
        # verification can already have been scheduled at the old depth.
        if (
            self.sampling is None
            and self._warmup
            and self.max_depth == 3
            and used == 3
            and accepted < 3
        ):
            self.sampling = True
        if self.sampling:
            if used == 1:
                self.partial_steps += 1
                self.run = self.run + 1 if accepted else 0
                self.recent_hits = (self.recent_hits + [int(accepted > 0)])[
                    -self.span :
                ]
            if (
                self.partial_steps >= self.budget
                or self.run >= self.streak
                or (
                    len(self.recent_hits) == self.span
                    and sum(self.recent_hits) < self.minimum
                )
            ):
                self.sampling = False
                self.cur = self._warmup[0]
            else:
                self.cur = 1
            super().observe(used, accepted, cycle_ms, time_sample=False)
            return
        super().observe(used, accepted, cycle_ms, time_sample=time_sample)


class Stable(Shallow):
    budget = 96
    streak = 24
    span = 16
    minimum = 4


@contextmanager
def install(mode, events=None):
    assert mode in ("base", "short", "hold", "stable", "both", "gdn")
    cls = Refresh if mode in ("base", "gdn") else Shallow
    if mode in ("stable", "both"):
        cls = Stable
    if mode == "short":

        class Brief(Shallow):
            budget = 16

        cls = Brief
    with (
        patch.object(runtime27, "Refresh", cls),
        install27("refresh", events) as counts,
    ):
        yield counts
