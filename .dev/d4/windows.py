from omlx.patches import qwen35_moe_routed_decode as rd, qwen35_moe_router as router
from unittest.mock import patch
import mlx.core as mx
from collections import Counter
import sys


def fast_header():
    s = router.TOPK_HEADER
    idx = s.index("  template <int K>\n  static METAL_FUNC void write")
    idx = s.index("    bool taken", idx)
    end = s.index("    omlx_router_topk_store", idx)
    f = """    uint key[PER];
    for (uint k=0;k<PER;k++) {
      const uint expert=((k/4)*32+lane)*4+(k%4);
      key[k]=metal::isnan(vals[k])? 0u: (((uint(as_type<ushort>(half(vals[k])))+1u)<<16) | expert);
    }
    float sel_p[K];
    uint sel_i[K];
    uint limit=0xffffffffu;
    for (int j=0;j<K;j++) {
      uint best=0;
      for(uint k=0;k<PER;k++) {
        best=max(best,key[k]<limit? key[k]:0u);
      }
      limit=simd_max(best);
      sel_p[j]=limit==0u? -INFINITY:float(as_type<half>(ushort((limit>>16)-1u)));
      sel_i[j]=limit==0u?uint(NE):(limit&0xffffu);
    }
"""
    return s[:idx] + f + s[end:]


def prepare():
    for dtype in [mx.float16]:
        for m in [2, 3, 4, 8, 16]:
            x = mx.concatenate(
                [mx.zeros((1, 256)), mx.random.normal((m - 1, 256)) * 5]
            ).astype(dtype)
            for _ in range(10):
                a = select(x, False)
                b = select(x, True)
                assert mx.array_equal(a[0], b[0]).item()
                assert mx.array_equal(a[1].view(mx.uint16), b[1].view(mx.uint16)).item()
                x = mx.random.randint(-5, 5, (m, 256)).astype(dtype)
    print("routing numerical checks OK")


def select(x, fast):
    router._SOFTMAX_TOPK_ROWS_KERNEL = kernels.get(fast)
    with patch.object(router, "TOPK_HEADER", fast_header() if fast else base):
        y = router.softmax_topk_rows(x, 8, 16)
    kernels[fast] = router._SOFTMAX_TOPK_ROWS_KERNEL
    return y


base = router.TOPK_HEADER
kernels = {}
mode = None
cache = {}
orig = rd._down_rows

saved = rd.routed_window


def routed(p, x, i, s):
    m = x.shape[0]
    g = 8 if "g" in mode else 2
    if (id(p), g) not in cache:
        t = [(key, g if key == "NSG" else v) for key, v in p.gate_up_template]
        assert (
            dict(t)["NI"] == dict(t)["NS"] == 512
            and dict(t)["TOPK"] == 8
            and dict(t)["RPS"] == 2
        )
        cache[id(p), g] = (p, t, g * (1 + 4608 // (2 * g)))
    plan, t, y = cache[id(p), g]
    assert p is plan
    h = p.window_gate_up_kernel(
        inputs=[x, *p.gate_up_operands, i, *p.shared_gate_up_operands],
        template=t + [("M", m)],
        grid=(32, y * m, 1),
        threadgroup=(32, g, 1),
        output_shapes=[(m, *p.gate_up_output)],
        output_dtypes=[p.dtype],
    )[0]
    return rd._window_down(p, h, i, s)


def switch(e, routing):
    global mode
    mode = routing
    rd.routed_window = routed
    rd._down_rows = (
        (lambda rows: 8 if rows in (2, 3, 4) else orig(rows))
        if "d" in routing
        else orig
    )
    router._SOFTMAX_TOPK_ROWS_KERNEL = kernels["k" in routing]


def audit(e, v):
    counts = Counter(g for (p, g) in cache)
    print(
        "audit",
        v,
        counts,
        rd._down_rows(2),
        router._SOFTMAX_TOPK_ROWS_KERNEL is kernels[True],
    )
    assert counts[8 if "g" in mode else 2] == 40
