"""Opt-in dispatch for the private extension in a single-request benchmark."""

from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx


@contextmanager
def install(fast, active=True):
    hits = []
    old = fast.sparse_gqa_attention
    supported = active and mx.device_info()["device_name"] == "Apple M1 Max"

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
            key_tile = 65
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
