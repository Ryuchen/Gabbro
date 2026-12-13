import time, statistics
from unittest.mock import patch
from tests.test_qwen35_moe_routed_decode import _block
import mlx.core as mx
from omlx.patches import qwen35_moe_routed_decode as rd


def code(mode):
    s = rd._DOWN_TAIL
    if mode == "stock":
        return s
    if "weight" in mode:
        s = s.replace(
            "part[slot * RPS + row] = static_cast<T>(result[row]);",
            """const T v = static_cast<T>(result[row]);
          part[slot * RPS + row] = slot == TOPK ? v : T(float(v) * float(scores[slot]));""",
        )
    if "gate" in mode:
        s = s.replace(
            "    if (simd_lid == 0)",
            """    if (slot == TOPK && simd_lid == 0) {
      T g = omlx_mlx_sigmoid<T>(GATE_VALUE);
      for (int row = 0; row < RPS; ++row) {
        result[row] = float(T(float(g) * float(T(result[row]))));
      }
    }
    if (simd_lid == 0)""",
        )
        s = (
            s[: s.index("      T sg;")]
            + """      const T sh = SHARED_VALUE;
"""
            + s[s.index("      y[h]") :]
        )
    if "reduce" in mode:
        prod = "part[j * RPS + int(simd_lid)]"
        if "weight" not in mode:
            prod = "T(float(" + prod + ") * float(scores[j]))"
        s = (
            s[: s.index("      T lane[8]")]
            + """      T acc = 0;
      for (int j = 0; j < TOPK; ++j) {
        const T p = """
            + prod
            + """;
        acc = T(float(p) + float(acc));
      }
"""
            + s[s.index("      const T sh" if "gate" in mode else "      T sg;") :]
        )
    if "early" in mode:
        a = s.index("      T sg;")
        b = s.index("      const T sh")
        sig = s[a:b]
        s = s[:a] + s[b:]
        s = s.replace("    threadgroup_barrier", sig + "    threadgroup_barrier")
    return s


if __name__ == "__main__":
    block = _block(2048, 512, bits=3, top_k=8, experts=256, dtype=mx.float16)
    modes = [
        "stock",
        "reduce",
        "weight-reduce",
        "weight-reduce-gate",
        "reduce-gate",
        "reduce-early",
    ]
    plans = {}
    for mode in modes:
        for fn in (rd._down_kernel, rd._down_window_kernel):
            fn.cache_clear()
        with patch.object(rd, "_DOWN_TAIL", code(mode)):
            plans[mode] = rd._build_plan(block)
    for m in (2, 1, 3, 4):
        xs = [
            (
                mx.random.normal((m, 4609)).astype(mx.float16),
                mx.argsort(mx.random.uniform(shape=(m, 256)))[:, :8],
                mx.random.uniform(shape=(m, 8)).astype(mx.float16),
            )
            for i in range(64)
        ]
        mx.eval(xs)

        def run(mode):
            p = plans[mode]
            out = [
                rd._window_down(p, *args) if m > 1 else rd._down(p, *args, (1, 2048))
                for args in xs
            ]
            mx.eval(out)
            return out

        ref = mx.stack(run("stock"))
        for mode in modes:
            got = mx.stack(run(mode))
            assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(), (
                m,
                mode,
            )
        times = {k: [] for k in modes}
        for rep in range(24):
            for mode in modes[rep % len(modes) :] + modes[: rep % len(modes)]:
                t = time.perf_counter()
                run(mode)
                times[mode].append((time.perf_counter() - t) * 1e6 / len(xs))
        print("us", m, {k: round(statistics.median(v), 2) for k, v in times.items()})
