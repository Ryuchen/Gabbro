from functools import cache

import mlx.core as mx


@cache
def paired():
    from mlx_vlm.models.qwen4_exp import hc_fused as h

    src = h._U2_SOURCE
    prefix = src[: src.index("    threadgroup T acts")]
    init = src[src.index("    const int s =") : src.index("    threadgroup_barrier")]
    compute = src[
        src.index("    {\n        const int c =") : src.index("    if (int(t) >= NO)")
    ]
    tail = src[src.index("    if (int(t) >= NO)") :]
    stage = (
        """
    threadgroup T acts[2][R];
    threadgroup float q[2][NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3);
    const int h = h0 + int(t >> 2);
    const int n = s * H + h;
    const bool inj_thread = INJ != 0 && threadgroup_position_in_grid.y == 0 && int(t) < HC;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 2; r++) {
    """
        + init[
            init.index("    const device float* pp") : init.index(
                "    const bool inj_thread"
            )
        ].replace("acts[i]", "acts[r][i]")
        + init[init.index("    T injv") :]
        + """
        if (inj_thread) inj[(size_t)r * HC + int(t)] = injv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int r = 0; r < 2; r++)
    """
    )
    work = compute.replace("acts + e", "acts[r] + e").replace("q[j *", "q[r][j *")
    finish = (
        """
    if (int(t) >= NO) return;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 2; r++) {
        const float xnv = float(xn[(size_t)r * K + n]);
    """
        + tail[
            tail.index("    const threadgroup float* qp") : tail.index(
                "    if (inj_thread)"
            )
        ].replace("qp = q +", "qp = q[r] +")
        + "\n}"
    )
    return mx.fast.metal_kernel(
        name="omlx_d9_up_pair",
        input_names=["xn", "parts", "up_w", "up_s", "up_b"],
        output_names=["mixed", "inj"],
        header=h._V2_HEADER,
        source=prefix + stage + work + finish,
    )


def up_pair(normed, parts, up, no, tgs):
    return paired()(
        inputs=[normed, parts, up.weight, up.scales, up.biases],
        template=[
            ("T", mx.float16),
            ("BITS_U", up.bits),
            ("GS_U", 64),
            ("K", 8192),
            ("R", 256),
            ("HC", 4),
            ("H", 2048),
            ("INJ", 1),
            ("NO", no),
            ("TGS", tgs),
        ],
        grid=(tgs, 8192 // no, 1),
        threadgroup=(tgs, 1, 1),
        output_shapes=[(2, 2048), (2, 4)],
        output_dtypes=[mx.float16] * 2,
    )


class Hyper:
    def __init__(self):
        from mlx_vlm.models.qwen4_exp import hc_fused as h

        self.h = h
        self.down = h._kernel_norm_down
        self.up = h._kernel_up_mix
        self.rps = h._down_rps
        self.threads = h._V2_UP_THREADS
        self.tuned = False
        self.audit = False
        self.count = 0

    def select(self, active, audit=False):
        self.audit = audit
        self.up_calls = 0
        self.bad = []
        self.count = 0
        self.h._kernel_norm_down = self.run_down if active else self.down
        self.h._kernel_up_mix = self.run_up if active else self.up

    def check(self, ref, out):
        for a, b in zip(ref, out, strict=True):
            if a is None:
                assert b is None
            else:
                if not mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item():
                    self.bad.append(
                        (a.shape, mx.sum(a != b).item(), mx.max(mx.abs(a - b)).item())
                    )
        self.count += 1

    def run_down(self, *args):
        if args[-1] is None or args[3:8] != (2, 4, 2048, 256, mx.float16):
            return self.down(*args)
        self.h._down_rps = lambda rows: 2 if self.tuned else 4
        try:
            out = self.down(*args)
        finally:
            self.h._down_rps = self.rps
        if self.audit:
            self.check(self.down(*args), out)
        return out

    def run_up(self, *args):
        n, p, rows, hc, hidden, rank, dtype, up, inject = args
        if (
            args[2:7] != (2, 4, 2048, 256, mx.float16)
            or not inject
            or up.group_size != 64
            or up.bits not in (5, 6)
        ):
            return self.up(*args)
        self.up_calls += 1
        if up.bits == 6:
            out = up_pair(n, p, up, 64 if self.tuned else 32, 256)
        else:
            self.h._V2_UP_THREADS = 256 if self.tuned else 128
            try:
                out = self.up(*args)
            finally:
                self.h._V2_UP_THREADS = self.threads
        if self.audit:
            self.check(self.up(*args), out)
        return out
