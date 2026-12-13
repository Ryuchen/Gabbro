"""Experimental single-request depth control for local Qwen4 verification."""

from contextlib import contextmanager
from unittest.mock import patch

from omlx.patches.mlx_lm_mtp import batch_generator as bg


class DeferSweep(bg._DepthController):
    """Keep verifying at depth three while the initial draft chain stays exact."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deferred = 0
        self.exact_start = self.max_depth == 3

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        if self.exact_start:
            self.exact_start = used == accepted == 3 and self.deferred < 32
            if self.exact_start and time_sample:
                self._warmup.insert(0, 3)
                self.deferred += 1
        super().observe(used, accepted, cycle_ms, time_sample=time_sample)


@contextmanager
def depth_strategy(active):
    if not active:
        yield
        return
    with patch.object(bg, "_DepthController", DeferSweep):
        yield
