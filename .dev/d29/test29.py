import mlx.core as mx
import pytest
from control29 import Refresh, Stable, install
from gdn29 import g, install_gdn, kernels, launch
from moe29 import pair_kernel, rd
from runtime27 import bg


def test_full():
    a, b = Stable(3), Refresh(3)
    for _ in range(32):
        for c in [a, b]:
            c.observe(3, 3, 33)
        assert a.cur == b.cur == 3 and a.t == b.t and a.p == b.p
    assert a.sampling is None


@pytest.mark.parametrize("period,n", [(0, 16), (1, 24), (2, 96)])
def test_resume(period, n):
    c = Stable(3)
    c.observe(3, 2, 36, time_sample=False)
    assert c.cur == 1 and not c.t
    for i in range(n):
        assert c.cur == 1
        c.observe(1, int(bool(period) and i % period == 0), 22)
    assert c.cur == 3 and c.partial_steps == n and c.sampling is False
    assert not c.t
    for d in (3, 2, 1, 0, 0, 0):
        c.observe(d, 0, 14 + d * 6)
    assert not c._warmup and len(c.t) == 4


def test_restore():
    old = (bg._DepthController, g._qwen4_prefill_kernels)
    with pytest.raises(RuntimeError), install("both"), install_gdn("r8", "h16"):
        assert isinstance(bg._DepthController(3), Stable)
        raise RuntimeError
    assert old == (bg._DepthController, g._qwen4_prefill_kernels)


def test_depth_two():
    a, b = Stable(2), Refresh(2)
    for _ in range(18):
        for c in (a, b):
            c.observe(c.cur, 0, 15 + 6 * c.cur)
        assert (a.t, a.p, a.cur) == (b.t, b.p, b.cur)


@pytest.mark.parametrize("m", [1, 3, 9, 65, 257])
def test_gdn_tail(m):
    mx.random.seed(547)
    t = mx.float16

    def rand(*shape):
        return mx.random.normal(shape, dtype=t)

    for i, key in enumerate(("r8", "h16")):
        if i == 0:
            args = [
                rand(1, m, 8192),
                rand(1, 3, 8192),
                rand(8192, 4, 1),
                mx.array(128**-0.5, dtype=t),
                mx.array(1.0, dtype=t),
                mx.array(m, dtype=mx.int32),
            ]
            tmpl = [
                ("T", t),
                ("HK", 16),
                ("HV", 32),
                ("DK", 128),
                ("DV", 128),
                ("NKEEP", 3),
                ("C", 8192),
                ("L2", 1),
            ]
            shapes = [(1, m, 16, 128), (1, m, 16, 128), (1, m, 32, 128), (1, 3, 8192)]
        else:
            args = [
                rand(1, m, 32, 128),
                rand(1, m, 32, 128),
                rand(128),
                mx.array(1.0e-6, dtype=mx.float32),
            ]
            tmpl = [("T", t), ("HV", 32), ("DV", 128)]
            shapes = [(1, m, 4096)]
        kw = dict(
            inputs=args,
            template=tmpl,
            grid=(32, m, (64, 32)[i]),
            threadgroup=(32, 1, 1),
            output_shapes=shapes,
            output_dtypes=[t] * len(shapes),
        )
        a, b = [launch(kernels(k)[i], k, kw) for k in ("base", key)]
        assert all(
            mx.array_equal(x.view(mx.uint16), y.view(mx.uint16)).item()
            for x, y in zip(a, b)
        )


@pytest.mark.parametrize("m,live", [(2, 1), (3, 3), (4, 3), (4, 4)])
def test_peer(m, live):
    mx.random.seed(831)
    t = mx.float16

    def w(n, bits, group):
        x = mx.random.normal((n, 2048), dtype=t) * 0.01
        return mx.quantize(x, bits=bits, group_size=group)

    x = mx.random.normal((m, 2048), dtype=t)
    ids = mx.stack([mx.roll(mx.arange(8, dtype=mx.uint32), j) for j in range(m)])
    args = [x, *w(8192, 3, 64), ids, *w(512, 8, 128), *w(512, 8, 128), *w(1, 8, 64)]
    base = rd._gate_up_window_kernel(
        rd._Format(3, 64, True, word_loads=True),
        rd._Format(8, 128, True),
        rd._Format(8, 64, True),
    )

    def call(fn):
        with rd.live_rows.window(mx.array([live]), m):
            return fn(
                inputs=args,
                template=[
                    ("T", t),
                    ("K", 2048),
                    ("NI", 512),
                    ("RPS", 2),
                    ("NSG", 8),
                    ("TOPK", 8),
                    ("NS", 512),
                    ("M", m),
                ],
                grid=(32, 8 * 289 * m, 1),
                threadgroup=(32, 8, 1),
                output_shapes=[(m, 4609)],
                output_dtypes=[t],
            )[0][:live]

    assert mx.array_equal(
        call(base).view(mx.uint16), call(pair_kernel("pair")).view(mx.uint16)
    ).item()
