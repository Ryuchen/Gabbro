from contextlib import contextmanager
from unittest.mock import patch

CADENCE = {"normal": (6, 3), "medium": (3, 6), "sparse": (2, 10), "first": (1, 40)}


@contextmanager
def cadence(mode):
    from mlx_vlm.models.qwen4_exp import language as lang

    assert lang._EAGER_DISPATCH
    warm, interval = CADENCE[mode]
    with (
        patch.object(lang, "_EAGER_DISPATCH_WARMUP", warm),
        patch.object(lang, "_EAGER_DISPATCH_EVERY", interval),
    ):
        yield
