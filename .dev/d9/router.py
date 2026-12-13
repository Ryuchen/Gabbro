"""Measure dense MoE routing with and without a logits buffer."""

import random
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SOURCE = """
    threadgroup T logits[NE];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.z;
    for (uint j=sg*R; j<NE; j+=NSG*R) {
        float values[R];
        omlx_router_gemv_rows<T,2048,R>(w+j*2048, x+row*2048,lane,values);
        if (!lane) {
            for(int i=0;i<R;i++) logits[j+i]=T(values[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) omlx_router_topk<T,NE>::template write<8>(logits,lane,indices+row*8,scores+row*8);
"""


def make_router(r):
    dt = mx.float16
    header = r._GEMV_ROWS_HEADER + r.TOPK_HEADER.replace(
        "const device ", "const threadgroup "
    )
    kernel = mx.fast.metal_kernel(
        name="omlx_d9_moe_router",
        input_names=["x", "w"],
        output_names=["indices", "scores"],
        header=header,
        source=SOURCE,
    )

    def candidate(x, w, sg, rows):
        return kernel(
            inputs=[x, w],
            template=[("T", dt), ("NE", 256), ("NSG", sg), ("R", rows)],
            grid=(32, sg, 2),
            threadgroup=(32, sg, 1),
            output_shapes=[(2, 8), (2, 8)],
            output_dtypes=[mx.uint32, dt],
        )

    return candidate


class Router:
    def __init__(self):
        from omlx.patches import qwen35_moe_routed_decode as m
        from omlx.patches import qwen35_moe_router as r

        self.module = m
        self.orig = m.routed_verify_window
        self.kernel = make_router(r)
        self.groups = 32
        self.packed = None
        self.count = 0

    def select(self, active, audit=False):
        self.count = 0
        self.check = audit
        self.module.routed_verify_window = self.run if active else self.orig

    def run(self, block, x):
        if x.shape != (1, 2, 2048):
            return self.orig(block, x)
        m = self.module
        plan = m.cached_per_module(
            block, "_omlx_routed_decode_plan", m._build_plan, depth=2
        )
        assert plan.fold and plan.top_k == 8 and plan.router_logits is not None
        w = block.gate.weight
        assert w.shape == (256, 2048) and w.dtype == x.dtype == mx.float16
        flat = x.reshape(2, 2048)
        route = self.kernel(flat, w, self.groups, 8)
        if self.packed is not None:
            plan = self.packed.get(block, plan)
        y = m.routed_window(plan, flat, *route)
        if self.check:
            expected = m.softmax_topk_rows(plan.router_logits(flat), 8)
            ref = self.orig(block, x)
            for a, b in zip([*route, y], [*expected, ref], strict=True):
                assert (
                    a.shape == b.shape
                    and mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
                )
        self.count += 1
        return y


def main():
    from omlx._torch_stub import install

    install()
    from omlx.patches import qwen35_moe_router as r

    candidate = make_router(r)
    mx.random.seed(123)
    dt = mx.float16
    items = [
        (
            mx.random.normal((2, 2048), dtype=dt),
            mx.random.normal((256, 2048), dtype=dt) * 0.02,
        )
        for _ in range(40)
    ]
    mx.eval(items)

    def ref(x, w):
        return r.softmax_topk_rows(r.router_gemv(w)(x), 8)

    modes = {"split": ref}
    for sg in (16, 32):
        for rows in (1, 4, 8):
            modes[f"{sg}x{rows}"] = lambda x, w, s=sg, n=rows: candidate(x, w, s, n)
    for x, w in [*items, (mx.zeros_like(items[0][0]), items[0][1])]:
        a = ref(x, w)
        for k, f in modes.items():
            b = f(x, w)
            assert all(
                mx.array_equal(z.view(mx.uint8), t.view(mx.uint8)).item()
                for z, t in zip(a, b, strict=True)
            ), k
    plans = [(x, r.router_gemv(w)) for x, w in items]
    times = {k: [] for k in modes}
    rand = random.Random(41)
    for j in range(17):
        for k, f in rand.sample(list(modes.items()), len(modes)):
            start = time.perf_counter()
            out = (
                [r.softmax_topk_rows(op(x), 8) for x, op in plans]
                if k == "split"
                else [f(x, w) for x, w in items]
            )
            mx.eval(out)
            if j:
                times[k].append((time.perf_counter() - start) * 25000)
    print(sorted((round(statistics.median(v), 3), k) for k, v in times.items()))


if __name__ == "__main__":
    main()
