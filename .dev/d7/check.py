import sys

sys.path.insert(0, ".dev")
import prefill
import native
import mlx.nn as nn
import mlx.core as mx
from omlx.patches import module_cache as mc, live_rows as lr

k = lr._LiveKernel(
    lambda **kw: kw["inputs"], lambda: lambda **kw: kw["inputs"], lambda kw: 2
)
m = nn.Module()
m.child = nn.Module()
m.child.sub = nn.Module()
m.child.sub.weight = mx.array([4])
for mode in ["plain", "rust", "plain", "rust"]:
    native.change(mode)

    def read():
        return mc.cached_per_module(m, "s", lambda x: object(), depth=2)

    a = read()
    assert read() is a
    m.child.sub.weight = mx.array([5])
    b = read()
    assert a is not b and read() is b
    m.train(not m.training)
    assert read() is not b
    assert k(inputs=[2]) == [2]
    with lr.window(mx.array([1]), 2):
        assert k(inputs=[2])[1].item() == 1
        with lr.paused():
            assert k(inputs=[2]) == [2]
    print(mode, native.counts())
native.change("plain")
