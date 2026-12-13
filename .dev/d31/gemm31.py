"""Private sorted affine prefill kernels for the M1 Max."""

import importlib.util
import sys
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from qsa28 import D, mx

tiles = {2: 32, 31: 32, 32: 32, 33: 32, 34: 32, 35: 64, 36: 64}


def preload():
    path = next((D / "lib/d31").glob("_ext*.so"))
    name = "omlx.custom_kernels.quant_matmul._ext"
    assert name not in sys.modules and mx.device_info()["device_name"] == "Apple M1 Max"
    spec = importlib.util.spec_from_file_location(name, path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules[name] = ext
    spec.loader.exec_module(ext)
    from omlx.custom_kernels.quant_matmul import fast

    assert fast._ext is ext


@contextmanager
def install_gemm(pair):
    from omlx.patches import qwen35_moe_weighted_sum as mws

    counts = Counter()
    if pair is None:
        yield counts
        return
    gate, down = pair
    assert tiles[gate] == tiles[down]
    old = mws._project_sorted
    config = mws._block_config

    def select(size, kind):
        if kind == "affine" and size >= 8192:
            return tiles[gate], gate
        return config(size, kind)

    def project(p, x, idx, blocks):
        if blocks is None or blocks[2] != gate:
            return old(p, x, idx, blocks)
        v = gate if p.input_dims == 2048 else down
        counts[str(v)] += 1
        return old(p, x, idx, (*blocks[:2], v))

    with (
        patch.object(mws, "_block_config", select),
        patch.object(mws, "_project_sorted", project),
    ):
        yield counts
