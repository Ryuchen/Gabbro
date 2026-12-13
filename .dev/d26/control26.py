from unittest.mock import patch

from strategy import DeferSweep, bg, depth_strategy


class RepeatCosts(DeferSweep):
    """Remeasure shallow verification costs after the initial deep draft."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.max_depth == 3:
            self._warmup[3:3] = [1, 2]


def controller(mode):
    return (
        patch.object(bg, "_DepthController", RepeatCosts)
        if mode == "repeat"
        else depth_strategy(True)
    )
