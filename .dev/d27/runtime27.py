from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mlx.core as mx
from head27 import q, variant
from strategy import DeferSweep, bg

from omlx.patches import qwen35_moe_routed_decode as rd


class Refresh(DeferSweep):
    """Remeasure an anomalously costly shallow step after repeated faster deeper steps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recent = {}
        self.pending = None
        self.refreshed = set()

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        warm = bool(self._warmup)
        if self.pending == used and not time_sample:
            self.pending = None
        if time_sample and self.pending == used:
            self.t[used] = cycle_ms
            self.refreshed.add(used)
            self.pending = None
        super().observe(used, accepted, cycle_ms, time_sample=time_sample)
        if (
            not time_sample
            or warm
            or self.probe_left
            or self.pending is not None
            or not used
        ):
            return
        samples = self.recent.setdefault(used, [])
        samples.append(cycle_ms)
        if len(samples) > 3:
            samples.pop(0)
        if len(samples) == 3:
            for d in range(used):
                if d not in self.refreshed and self.t.get(d, 0) > max(samples):
                    self.cur = self.pending = d
                    break


@contextmanager
def install27(mode, events=None):
    if mx.device_info()["device_name"] != "Apple M1 Max":
        raise RuntimeError("M1 Max only")
    base = Refresh if mode == "refresh" else DeferSweep

    class Trace(base):
        def observe(self, used, accepted, cycle_ms, time_sample=True):
            super().observe(used, accepted, cycle_ms, time_sample=time_sample)
            events.append(
                dict(
                    d=used,
                    a=accepted,
                    ms=cycle_ms,
                    timed=time_sample,
                    next=self.cur,
                    cost=dict(self.t),
                    p=list(self.p),
                    exit=self.EXIT_MARGIN,
                    refresh=sorted(getattr(self, "refreshed", ())),
                )
            )

    counts = Counter()
    old = q._plan
    plans = {}

    def plan(layer, x, rows):
        p = old(layer, x, rows)
        if (
            rows in (2, 3, 4)
            and p is not None
            and x.dtype == mx.float16
            and layer.weight.shape == (248320, 384)
            and layer.bits == 6
            and layer.group_size == 64
            and x.shape[-1] == 2048
            and p.kernel is q._kernel(6, 64, True, True)
        ):
            if p not in plans:
                plans[p] = variant(p, "wide")
            counts["head" + str(rows)] += 1
            return plans[p]
        return p

    raw = rd.routed_window

    def routed(p, x, ids, scores):
        m = x.shape[0]
        if (
            m not in (3, 4)
            or p.gate_up_output != (4609,)
            or p.dtype != mx.float16
            or p.hidden != 2048
            or p.top_k != 8
            or p.gate_up_operands[0].shape[-1] != 192
        ):
            return raw(p, x, ids, scores)
        counts["moe" + str(m)] += 1
        h = p.window_gate_up_kernel(
            inputs=[x, *p.gate_up_operands, ids, *p.shared_gate_up_operands],
            template=[(k, 8 if k == "NSG" else v) for k, v in p.gate_up_template]
            + [("M", m)],
            grid=(32, 8 * (1 + 4608 // 16) * m, 1),
            threadgroup=(32, 8, 1),
            output_shapes=[(m, *p.gate_up_output)],
            output_dtypes=[p.dtype],
        )[0]
        return rd._window_down(p, h, ids, scores)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(bg, "_DepthController", Trace if events is not None else base)
        )
        if mode != "base":
            stack.enter_context(patch.object(q, "_plan", plan))
        if mode in ("both", "refresh"):
            stack.enter_context(patch.object(rd, "routed_window", routed))
        yield counts
