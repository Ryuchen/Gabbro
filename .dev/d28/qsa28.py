import importlib.util
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

D = Path(__file__).resolve().parents[1]
if Path.home() != D / "home":
    raise RuntimeError("Run via .dev/run")
sys.path[:0] = [str(D), str(D.parent)]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def extension():
    p = next((D / "lib/d28").glob("_ext*.so"))
    name = "omlx.custom_kernels.attention._ext"
    assert name not in sys.modules
    spec = importlib.util.spec_from_file_location(name, p)
    ext = importlib.util.module_from_spec(spec)
    sys.modules[name] = ext
    spec.loader.exec_module(ext)
    from omlx.custom_kernels.attention import fast

    assert fast._ext is ext
    return fast


@contextmanager
def dispatch(fast, tile):
    assert 65 <= tile <= 73
    hits = []
    old = fast.sparse_gqa_attention
    supported = mx.device_info()["device_name"] == "Apple M1 Max"

    def dispatch(
        queries,
        keys,
        values,
        selected_blocks,
        scale,
        q_offset,
        *,
        key_tile=128,
        dimension_tile=32,
        stream=None,
    ):
        if (
            supported
            and key_tile == 64
            and dimension_tile == 64
            and queries.ndim == 4
            and queries.shape[0:2] == (1, 16)
            and queries.shape[-1] == 256
            and keys.ndim == 4
            and keys.shape[:2] == (1, 2)
            and keys.shape[-1] == 256
            and keys.shape == values.shape
            and queries.dtype == keys.dtype == values.dtype == mx.float16
            and selected_blocks.shape == (1, 1, queries.shape[2], 512)
            and selected_blocks.dtype == mx.uint32
            and q_offset >= 0
            and q_offset + queries.shape[2] <= keys.shape[2]
        ):
            key_tile = tile
            hits.append((queries.shape[2], q_offset))
        return old(
            queries,
            keys,
            values,
            selected_blocks,
            scale,
            q_offset,
            key_tile=key_tile,
            dimension_tile=dimension_tile,
            stream=stream,
        )

    with patch.object(fast, "sparse_gqa_attention", dispatch):
        yield hits
