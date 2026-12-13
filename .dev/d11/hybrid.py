"""One-engine experiment. Load just Qwen4 GDN gates on a single ANE."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def prepare(kind):
    from omlx.custom_kernels.quant_matmul import ane
    from omlx.patches import qwen35_ane_prefill as ap

    from .dual8 import ProjectionPlans

    plans = ProjectionPlans()
    with ExitStack() as stack:
        if kind in ("int8", "int8-a8"):
            compile_gdn = ap._compile_gdn

            def compile_w8(module, cfg):
                return plans.convert(module, compile_gdn(module, cfg))

            stack.enter_context(patch.object(ap, "_compile_gdn", compile_w8))
        if kind in ("fp16", "int8", "int8-a8", "mixed"):
            # No shared experts in the calibration set. Keep the existing
            # compilation, lifecycle and memory accounting for GDN intact.
            stack.enter_context(
                patch.object(ap, "_eligible_pair", lambda module: False)
            )
        if kind == "fp16":
            stack.enter_context(
                patch.object(ane, "ane_compile_linear", ane.ane_compile_fp16_linear)
            )
        yield plans
        if kind in ("int8", "int8-a8") and len(plans.items) != 30:
            raise RuntimeError(f"Incomplete W8 coverage: {plans.report()}")


def settings(tile, kind, share=0.25):
    return dict(
        qwen35_ane_prefill_enabled=kind != "stock",
        qwen35_ane_prefill_dual_ane=False,
        qwen35_ane_prefill_sequence_length=tile,
        qwen35_ane_prefill_gdn=True,
        qwen35_ane_prefill_gdn_fraction=0.5,
        qwen35_ane_prefill_fraction=share,
        qwen35_ane_prefill_max_layers=40,
        qwen35_ane_prefill_gdn_max_layers=30,
        qwen35_ane_prefill_cpu_enabled=False,
    )


@contextmanager
def dispatch(mode):
    from omlx.patches import qwen35_ane_prefill as ap
    from omlx.patches import qwen35_gdn_prework as pre
    from omlx.patches import qwen35_q4_mlp as mlp

    original = pre._qwen4_prefill
    stats = {"fused_layers": 0}

    def count(module, inputs, cache, projections=None):
        if projections is not None:
            stats["fused_layers"] += 1
        return original(module, inputs, cache, projections)

    with ExitStack() as stack:
        stack.enter_context(patch.object(pre, "_qwen4_prefill", count))
        if mode not in ("shared", "both"):
            stack.enter_context(
                patch.object(ap, "_backend", lambda *args, **kwargs: None)
            )
        if mode in ("gpu", "shared"):
            stack.enter_context(patch.object(mlp, "_LM_GDN_PREFILL_BACKEND", None))
        if mode in ("gdn", "both"):
            stack.enter_context(patch.object(pre, "_QWEN4_PREFILL_ENABLED", False))
        yield stats


def install_server(kind, view, trace=False):
    """Apply the experiment only to this launcher's single Qwen4 model."""
    from pathlib import Path

    from omlx.custom_kernels.quant_matmul import ane
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.patches import qwen35_ane_prefill as ap

    from .dual8 import audit

    original = VLMBatchedEngine.start
    generate = VLMBatchedEngine.generate
    stream_generate = VLMBatchedEngine.stream_generate

    async def start(engine):
        if Path(engine._model_name).resolve() != view.resolve():
            return await original(engine)
        with prepare(kind) as plans:
            await original(engine)
        if plans.items:
            print("GDN GPU Q8", plans.report(), flush=True)
        status = ap.qwen35_ane_prefill_status(engine._vlm_model)
        print("Qwen4 hybrid", kind, status, flush=True)
        if not status["gdn_layers"] or status["dual_ane_layers"]:
            await engine.stop()
            raise RuntimeError("No single-ANE GDN programs were loaded")

    @contextmanager
    def counters():
        import json

        with audit(kind == "int8-a8") as widths:
            if trace:
                if not ane.ane_profile_set_enabled(True):
                    raise RuntimeError("Native phase counters unavailable")
                ane.ane_profile_reset()
            try:
                yield
            finally:
                if trace:
                    ane.ane_profile_set_enabled(False)
                    profile = ane.ane_profile_snapshot()
                    profile.update(
                        gpu_bits=dict(widths),
                        activation_quantized=kind == "int8-a8",
                        mode=kind,
                    )
                    print("ANE_MEASURE " + json.dumps(profile), flush=True)

    async def complete(engine, *args, **kwargs):
        with counters():
            return await generate(engine, *args, **kwargs)

    async def stream(engine, *args, **kwargs):
        with counters():
            async for item in stream_generate(engine, *args, **kwargs):
                yield item

    VLMBatchedEngine.start = start
    if trace or kind == "int8-a8":
        VLMBatchedEngine.generate = complete
        VLMBatchedEngine.stream_generate = stream
