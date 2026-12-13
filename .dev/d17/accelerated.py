from dataclasses import replace

import mlx.core as mx
from controller import Controller
from hyper import Hyper
from layers import Layers
from mixed import Fusion
from router import Router

from omlx.patches.mlx_lm_mtp import batch_generator as bg


class Accelerated:
    def __init__(self, e, lm):
        counts = 0
        for layer in lm.model.layers:
            if not layer.is_linear:
                continue
            g = layer.linear_attn
            st = g._omlx_ane_gdn_state
            assert (
                not st.b_outputs
                and st.bits == g.in_proj_qkv.bits
                and st.qkv_outputs == 8192
            )
            n = 1024
            w = mx.contiguous(
                mx.dequantize(
                    st.weight[:n],
                    st.scales[:n],
                    st.biases[:n],
                    bits=st.bits,
                    group_size=st.group_size,
                )
            )
            mx.eval(w)
            assert w.dtype == mx.float16
            g._omlx_ane_gdn_state = replace(
                st,
                cpu_outputs=n,
                cpu_weight=w,
                weight=st.weight[n:],
                scales=st.scales[n:],
                biases=st.biases[n:],
            )
            tri = g._omlx_ane_gdn_state
            mx.eval(tri.weight, tri.scales, tri.biases)
            counts += 1
        assert counts == 30
        self.controller = Controller()
        self.layers = Layers(e)
        self.fusion = Fusion(e)
        self.router = Router()
        self.hyper = Hyper()
        self.verify = bg._run_verify_cycle_chain
        self.ready = False
        bg._run_verify_cycle_chain = self.step

    def step(self, b, s, **kwargs):
        assert not kwargs
        initialize = not self.ready and s.drafts.size == 1
        if initialize:
            self.layers.select("plain")
        self.controller.run(b, s)
        if initialize:
            self.ready = True
            self.layers.select("graph")

    def reset(self):
        self.controller.close()
        self.controller.starts = 0
        self.layers.select("graph")
        self.fusion.select(True)
        self.router.select(True)
        self.hyper.select(True)

    def info(self):
        assert not self.hyper.bad and not self.hyper.h._FAILURE_LOGGED
        return dict(
            starts=self.controller.starts,
            reused=self.layers.count["reused"],
            plans=len(self.layers.plans),
            router=self.router.count,
            fused=self.fusion.count["fused"],
        )

    def close(self):
        bg._run_verify_cycle_chain = self.verify
        self.controller.close()
        self.layers.select("plain")
        self.fusion.select(False)
        self.router.select(False)
        self.hyper.select(False)
