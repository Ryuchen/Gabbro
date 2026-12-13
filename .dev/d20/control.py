from contextlib import contextmanager
from unittest.mock import patch

from moe import convert, rd

from omlx.patches.mlx_lm_mtp import batch_generator as bg


class PairedDepth(bg._DepthController):
    """Remeasure both draft depths before the first score decision."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.max_depth == 2:
            self._warmup[:2] = [2, 1, 1, 2]

    def _update_time(self, used, cycle_ms):
        if (
            self._warmup
            and used > 0
            and self.t_age.get(used, float("inf")) != float("inf")
        ):
            self.t[used] = (self.t[used] + cycle_ms) / 2
            return
        super()._update_time(used, cycle_ms)


@contextmanager
def mode_context(mode):
    if mode not in ("base", "both", "paired", "batch", "row"):
        raise ValueError(mode)
    from mlx_vlm.models.qwen4_exp import language as lang

    old = rd.routed_window

    def routed(p, x, ids, scores):
        if mode == "row":
            p = convert(p, None, "row")
        return old(p, x, ids, scores)

    if mode == "base":
        yield
        return
    ctrl = PairedDepth if mode != "batch" else bg._DepthController
    warm, interval = (6, 3) if mode == "paired" else (3, 6)
    assert lang._EAGER_DISPATCH and (
        lang._EAGER_DISPATCH_WARMUP,
        lang._EAGER_DISPATCH_EVERY,
    ) == (6, 3)
    with (
        patch.object(bg, "_DepthController", ctrl),
        patch.object(lang, "_EAGER_DISPATCH_WARMUP", warm),
        patch.object(lang, "_EAGER_DISPATCH_EVERY", interval),
        patch.object(rd, "routed_window", routed if mode == "row" else old),
    ):
        yield
