from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from s8 import Linear, cpu, decode, encode, round8, stats


def moe(self, x):
    probs = mx.softmax(self.gate(x), axis=-1, precise=True)
    k = self.top_k
    ids = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(probs, ids, axis=-1)
    if self.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    s = self.switch_mlp
    gate, up = mx.split(s.gate_up_proj(x, ids, k), 2, axis=-1)
    expert = s.down_proj(nn.silu(gate) * up, ids)
    y = (expert * scores[..., None]).sum(axis=-2)
    shared = self.shared_expert
    h = shared.down_proj(nn.silu(shared.gate_proj(x)) * shared.up_proj(x))
    return y + mx.sigmoid(self.shared_expert_gate(x)) * h


def convert(lm):
    from omlx.custom_kernels.quant_matmul import fast

    print("available", fast.oq_a8_available(), flush=True)
    hist = Counter()
    for prefix, root in [("main", lm), ("mtp", lm.get_mtp_module())]:
        for layer in lm.model.layers if root is lm else root.layers:
            sw = layer.mlp.switch_mlp
            assert "gate_up_proj" in sw
            del sw.gate_proj, sw.up_proj
        for path, mod in root.named_modules():
            if hasattr(mod, "_compiled_forward"):
                mod._compiled_forward = None
            for key, child in list(mod.items()):
                if (
                    isinstance(child, (nn.QuantizedLinear, nn.Linear))
                    or type(child).__name__ == "QuantizedSwitchLinear"
                ):
                    hist[str(getattr(child, "bits", "fp16"))] += 1
                    factory = Linear
                    mod[key] = factory(child, prefix + "." + path + "." + key)
                elif isinstance(child, nn.Conv1d) or type(child).__name__.startswith(
                    "Qwen4ExpRMSNorm"
                ):
                    assert child.weight.dtype == mx.float16
                    child.weight = round8(child.weight.reshape(-1, 64)).reshape(
                        child.weight.shape
                    )
                    mx.eval(child.weight)
                    hist["norm_conv_qdq"] += 1
            for k in ("A_log", "dt_bias"):
                v = getattr(mod, k, None)
                if isinstance(v, mx.array):
                    hist[k + "_" + str(v.dtype)] += 1
                    if v.dtype == mx.float16:
                        mod[k] = round8(mx.pad(v, [(0, 64 - v.size)]))[: v.size]
                        mx.eval(mod[k])
            if path.endswith("mlp.switch_mlp"):
                mx.clear_cache()
                print(path, round(mx.get_active_memory() / 2**30, 2), flush=True)
    mx.clear_cache()
    print("layout", hist, mx.get_active_memory() / 2**30, flush=True)
    return dict(hist)


def hybrid_gdn(g, x, target_verify=False):
    from omlx.custom_kernels.quant_matmul import ane

    if x.shape[1] != 1024:
        return None
    state = g._omlx_ane_gdn_state
    p = g.in_proj_qkv
    q, a = encode(x)
    n = 1024
    gpu = p.forward(q, a, x.dtype, start=n)
    planar = mx.contiguous(decode(q, a, x.dtype)[0].T)
    z = mx.contiguous(ane._ext.ane_planar(planar, state.model).T)[None]
    mx.async_eval(gpu, z)
    c = cpu(q, a, p, n).astype(x.dtype)
    stats["cpu_sdot"] += 1
    stats["ane_z"] += 1
    return mx.concatenate([c, gpu], axis=-1), round8(z), g.in_proj_b(x), g.in_proj_a(x)


@contextmanager
def integer(lm):
    from mlx_vlm.models.qwen4_exp import language as lang

    from omlx.patches import qwen35_q4_mlp as mlp

    layer = type(lm.model.layers[0])
    orig = layer.__call__

    def residual(self, x, *args, **kwargs):
        stats["layers"] += 1
        return orig(self, round8(x), *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(type(lm.model.layers[0].mlp), "__call__", moe))
        stack.enter_context(patch.object(mlp, "_LM_GDN_PREFILL_BACKEND", hybrid_gdn))
        stack.enter_context(patch.object(layer, "__call__", residual))
        for key in ("compatible", "prefill_compatible", "dense_compatible"):
            stack.enter_context(patch.object(lang.hc_fused, key, lambda *a, **k: False))
        stack.enter_context(
            patch.object(
                lang.Qwen4ExpAttention,
                "_fused_projections_ready",
                lambda *a, **k: False,
            )
        )
        yield


def pack(cache):
    mem = []
    for c in cache:
        group = []
        for x in c.state:
            if x is not None and x.dtype == mx.float16:
                q, s = encode(x)
                group.append((q, s, x.dtype))
            else:
                if x is not None and x.dtype == mx.float32:
                    stats["fp32_preserved"] += 1
                group.append(x)
        mem.append(group)
    return mem


def unpack(cache, mem):
    for c, group in zip(cache, mem, strict=True):
        values = [decode(*x) if isinstance(x, tuple) else x for x in group]
        c.state = values if hasattr(c, "cache") else tuple(values)
    return cache
