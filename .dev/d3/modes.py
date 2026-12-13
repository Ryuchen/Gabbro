from omlx.patches import row_exact_qmv as qmv
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from unittest.mock import patch
import mlx.core as mx
import math

original = bg._coarse_draft_head
coarse_cache = {}
mode = "stock"


def coarse(model):
    h = original(model)
    if h is None:
        return
    q = h.coarse
    if id(q) not in coarse_cache:
        print("coarse", q.bits, q.group_size, q.weight.shape, q.scales.dtype)
        coarse_cache[id(q)] = qmv.rows_qmv(
            q.weight,
            q.scales,
            q.biases,
            3,
            128,
            "affine",
            mx.float16,
            lambda rows: (8, 1),
            unrolled=True,
        )
    h.coarse = coarse_cache[id(q)]
    return h


def configure(lm, name):
    global mode
    bg._coarse_draft_head = coarse if name in ("head", "draft") else original
    layer = lm.lm_head
    if not hasattr(configure, "plans"):
        configure.plans = {}
        init = qmv._Plan.__init__

        def plan(self, linear, x, rows):
            if mode == "head" and linear is layer and rows in (2, 3):
                with patch.object(qmv, "_launch_geometry", return_value=(rows, 5)):
                    init(self, linear, x, rows)
                    print("verify", rows, self.template, flush=True)
            else:
                init(self, linear, x, rows)

        qmv._Plan.__init__ = plan
    old = layer.__dict__.pop("_omlx_row_exact_plans", None)
    if old is not None:
        configure.plans[mode] = old
    layer.__dict__["_omlx_row_exact_plans"] = configure.plans.get(name, {})
    mode = name


def opts(Log):
    class Cal(Log):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.obs = [0] * self.max_depth

        def observe(self, used, accepted, cycle_ms, time_sample=True):
            for j in range(min(used, accepted + 1)):
                self.obs[j] += 1
                alpha = max(self.ALPHA, 1 / (self.obs[j] + 2))
                prev = self._p_eff(j)
                self.p[j] = prev + (float(j < accepted) - prev) * (
                    alpha - self.ALPHA
                ) / (1 - self.ALPHA)
            super().observe(used, accepted, cycle_ms, time_sample)

    class Smooth(Log):
        def _t_est(self, d):
            cost = super()._t_est(d)
            if (
                1 <= d <= self.max_depth
                and len(self.t) == self.max_depth + 1
                and self.max_depth == 3
            ):
                delta = (self.t[1] + self.t[3] - 2 * self.t[2]) / 6
                return max(0.01, cost + (2 if d == 2 else -1) * delta)
            return cost

    return {"stock": Log, "cal": Cal, "smooth": Smooth, "draft": Log, "head": Log}
