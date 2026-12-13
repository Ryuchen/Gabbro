from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mlx.core as mx


@contextmanager
def tiled(layers, mode="shared"):
    """Match the 8192-row reference for Qwen4 gate projections in an isolated run."""
    if mode not in ("shared", "gdn"):
        raise ValueError(mode)
    modules = [
        getattr(b.linear_attn, k)
        for b in layers
        if b.is_linear
        for k in ("in_proj_a", "in_proj_b")
    ]
    if mode == "shared":
        modules.extend(b.mlp.shared_expert_gate for b in layers)
    keys = {id(v) for v in modules}
    hits = []

    def wrapper(orig):
        def forward(obj, x, *args, **kw):
            if id(obj) in keys and x.ndim == 3 and x.shape[1] > 8192:
                hits.append(x.shape[1])
                parts = []
                for i in range(0, x.shape[1], 8192):
                    parts.append(
                        orig(obj, mx.contiguous(x[:, i : i + 8192]), *args, **kw)
                    )
                return mx.concatenate(parts, axis=1)
            return orig(obj, x, *args, **kw)

        return forward

    with ExitStack() as stack:
        for cls in {type(mod) for mod in modules}:
            stack.enter_context(patch.object(cls, "__call__", wrapper(cls.__call__)))
        yield hits
