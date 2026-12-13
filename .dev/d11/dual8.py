"""Model-local W8 prefill state and precision audit for the M1 Max experiment."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import mlx.core as mx


def expand(weight, scales, biases, bits, group):
    if bits == 8:
        return weight
    if bits not in (5, 6) or group != 64 or weight.dtype != mx.uint32:
        raise ValueError("Expected affine Q5 or Q6, GS64")
    # Decode integer codes with an identity affine transform. No second fit.
    codes = mx.dequantize(
        weight, mx.ones_like(scales), mx.zeros_like(biases), bits=bits, group_size=group
    )
    packed = mx.contiguous(codes.astype(mx.uint8)).view(mx.uint32)
    before = mx.dequantize(weight, scales, biases, bits=bits, group_size=group)
    after = mx.dequantize(packed, scales, biases, bits=8, group_size=group)
    if not mx.array_equal(before.view(mx.uint8), after.view(mx.uint8)).item():
        raise ValueError("GPU Q8 expansion changed reconstructed weights")
    return packed


class ProjectionPlans:
    def __init__(self):
        self.items = []
        self.extra = 0

    def convert(self, module, state):
        if state is None or state.cpu_outputs or state.model1 is not None:
            raise ValueError("Expected a compiled single-ANE GDN projection")
        if any(
            m.bits != 8 for m in (module.in_proj_z, module.in_proj_a, module.in_proj_b)
        ):
            raise ValueError("Expected 8-bit Z, A and B")
        w = expand(
            state.weight, state.scales, state.biases, state.bits, state.group_size
        )
        if w is not state.weight:
            self.extra += w.nbytes
        converted = replace(state, weight=w, bits=8)
        self.items.append((module, state, converted))
        return converted

    def report(self):
        return dict(
            source=dict(Counter(old.bits for _, old, _ in self.items)),
            gpu_q8=sum(new.bits == 8 for _, _, new in self.items),
            extra_bytes=self.extra,
        )

    @contextmanager
    def original(self):
        for module, old, _ in self.items:
            module._omlx_ane_gdn_state = old
        try:
            yield
        finally:
            for module, _, new in self.items:
                module._omlx_ane_gdn_state = new


def activation(x):
    from omlx.custom_kernels.quant_matmul import fast

    codes, scale, _ = fast.oq_a8_quantize(mx.contiguous(x), act_mode=1)
    if codes.dtype != mx.int8:
        raise TypeError(codes.dtype)
    grouped = codes.reshape(*scale.shape, 64)
    return (
        (grouped.astype(mx.float32) * scale[..., None]).reshape(x.shape).astype(x.dtype)
    )


@contextmanager
def audit(a8=False):
    from omlx.custom_kernels.quant_matmul import ane

    original = ane.ane_affine_qmm_t
    widths = Counter()

    def apply(x, w, scales, biases, model, bits, *args, **kwargs):
        widths[bits] += 1
        if a8:
            if bits != 8:
                raise ValueError("A8 test requires Q8 on the GPU")
            x = activation(x)
        return original(x, w, scales, biases, model, bits, *args, **kwargs)

    with patch.object(ane, "ane_affine_qmm_t", apply):
        yield widths
