import statistics
import time
from collections import Counter

import mlx.core as mx

from omlx.patches import qwen35_moe_routed_decode as rd


def measure(layer):
    plan = rd._build_plan(layer)
    print(
        "plan",
        plan
        and (
            plan.fold,
            plan.gate_up_template,
            plan.down_template,
            bool(plan.router_logits),
        ),
    )
    if not plan or not plan.fold:
        return
    from unittest.mock import patch

    orig = rd.TOPK_HEADER
    old = orig[orig.index("template <int NE>\nstruct omlx_router_topk<bfloat16_t") :]
    new = (
        old.replace("bfloat16_t", "half")
        .replace(
            "(as_type<uint>(vals[k]) >> 16)", "uint(as_type<ushort>(half(vals[k])))"
        )
        .replace(
            "as_type<float>(((sel >> 16) - 1u) << 16)",
            "float(as_type<half>(ushort((sel >> 16) - 1u)))",
        )
    )
    with patch.object(rd, "TOPK_HEADER", orig + new):
        rd._gate_up_topk_kernel.cache_clear()
        alt = rd._build_plan(layer)
    rd._gate_up_topk_kernel.cache_clear()
    mx.random.seed(123)
    orig_down = rd._down_rows
    with patch.object(rd, "_GATE_UP_ROWS", 1):
        narrow = rd._build_plan(layer)
    with patch.object(rd, "_GATE_UP_ROWS", 4):
        wide = rd._build_plan(layer)
    for m in [1, 2, 3, 4]:
        xs = [mx.random.normal((m, 2048)).astype(mx.float16) for i in range(32)]
        mx.eval(xs)

        def run(mode, m=m, xs=xs):
            out = []
            rd._down_rows = (
                (lambda rows: int(mode[-1])) if mode.startswith("down") else orig_down
            )
            for x in xs:
                p = {"packed": alt, "narrow": narrow, "wide": wide}.get(mode, plan)
                logits = (
                    p.router_logits(x)
                    if p.router_logits
                    else (
                        layer.gate(x) if m == 1 else rd.row_exact_linear(layer.gate, x)
                    )
                )
                if mode == "split" or (mode != "fold" and mode != "packed" and m > 3):
                    inds, scores = rd.softmax_topk_rows(logits, 8)
                    y = (rd.routed_decode if m == 1 else rd.routed_window)(
                        p, x, inds, scores
                    )
                else:
                    y = (
                        rd.routed_decode_logits if m == 1 else rd.routed_window_logits
                    )(p, x, logits)
                out.append(y)
            mx.eval(out)
            return out

        modes = ["split", "fold", "packed", "down1", "down2", "down4", "narrow", "wide"]
        ref = mx.stack(run("split"))
        for mode in modes:
            got = mx.stack(run(mode))
            print(
                "match",
                mode,
                m,
                mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(),
            )
        times = {k: [] for k in modes}
        for rep in range(16):
            for mode in modes[rep % len(modes) :] + modes[: rep % len(modes)]:
                t = time.perf_counter()
                run(mode)
                times[mode].append(round((time.perf_counter() - t) * 1e6 / len(xs), 2))
        print("us", m, {k: statistics.median(v) for k, v in times.items()})
    rd._down_rows = orig_down
    calls = Counter()
    orig_folds = rd._topk_folds

    def folds(plan, logits):
        choice = orig_folds(plan, logits)
        calls[(logits.shape, choice)] += 1
        if sum(calls.values()) in (100, 500, 1300, 3000):
            print("calls", calls)
        return choice

    rd._topk_folds = folds


def setup(variants, controller, layer):
    measure(layer)

    class Rolling(controller):
        def observe(self, used, accepted, cycle_ms, time_sample=True):
            # One more chain at the current depth is already in flight.
            pending = self.cur
            if self._warmup and time_sample:
                if used in self._warmup:
                    self._warmup.remove(used)
                self._warmup.insert(0, used)
            super().observe(used, accepted, cycle_ms, time_sample)
            if self._warmup and len(self._warmup) > 1 and self._warmup[0] == pending:
                self.cur = self._warmup[1]

    variants["roll"] = Rolling
