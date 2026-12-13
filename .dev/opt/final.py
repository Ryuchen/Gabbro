"""Measure the project's actual deployment or reproduce the pre-change baseline."""

import sys
import importlib.util
import runpy
from pathlib import Path
from unittest.mock import patch
from collections import Counter

import mlx.core as mx

D = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(D), str(D.parent)]
base = sys.argv[1] == "original"
assert sys.argv[1] in ("original", "combined")
if base:
    path = next((D / "lib/skip").rglob("_ext*.so"))
    spec = importlib.util.spec_from_file_location(
        "omlx.custom_kernels.attention._ext", path
    )
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    sys.modules[spec.name] = ext
from prefill import VLMBatchedEngine
from omlx.patches import qwen35_q4_mlp as mlp
from omlx.custom_kernels.attention import _ext

print("extension", _ext.__file__)
orig = VLMBatchedEngine.start


async def inspect(self, *a, **kw):
    if base:
        with patch.object(mlp, "get_mlx_device_name", return_value=None):
            await orig(self, *a, **kw)
    else:
        await orig(self, *a, **kw)
    counts = Counter(
        l._route_q8_min_tokens
        for _, l in self._adapter._language_model.named_modules()
        if type(l) is mlp._VLMQuantizedPrefillLinear
        and l.bits == 8
        and l.weight.shape[0] % 64 == 0
    )
    print("q8 floors", counts)
    assert counts == {(16384 if base else 8191): 76}


VLMBatchedEngine.start = inspect
sys.argv = [
    str(D / "prefill.py"),
    "--lengths",
    "8192",
    "--tokens",
    "64",
    "--repeats",
    "3",
    "--trust-remote-code",
    "--tag",
    "opt" + sys.argv[1],
]
runpy.run_path(sys.argv[0], run_name="__main__")
