import mlx.core as mx
from metal import deq, get, inputs, orig, run

data = inputs()
for name in ["0a", "0b", "0s"]:
    x, q, ref = get(data, name)
    w = deq(q)
    print(name, x.shape, w.shape, w.dtype)
    for p in (0, -1, 1, 2, 4, 8, 16):
        if p == 0:
            y = orig(x, q)
        elif p < 0:
            y = mx.concatenate([orig(x[:, :8192], q), orig(x[:, 8192:], q)], axis=1)
        else:
            y = run(x, w, p)
        print(
            p,
            mx.sum(y != ref).item(),
            mx.max(mx.abs(y - ref)).item(),
            mx.sum(y != orig(x, q)).item(),
        )
