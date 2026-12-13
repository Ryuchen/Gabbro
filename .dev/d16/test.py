from s8 import Linear, cpu, decode, encode, mx, nn

mx.random.seed(123)
for bits in (3, 4, 5, 6, 8, 0):
    for gs in (64, 128):
        w = mx.random.normal((32, 2048)).astype(mx.float16)
        x = mx.random.normal((6, 2048)).astype(mx.float16)
        q, a = encode(x)
        if bits:
            u, s, b = mx.quantize(w, bits=bits, group_size=gs)
            m = nn.QuantizedLinear(2048, 32, bias=False, bits=bits, group_size=gs)
            m.weight, m.scales, m.biases = u, s, b
            ref = mx.dequantize(u, s, b, bits=bits, group_size=gs).astype(mx.float32)
            codes = mx.dequantize(
                u, mx.ones_like(s), mx.zeros_like(b), bits=bits, group_size=gs
            ).astype(mx.float32)
            ref = (codes.reshape(32, -1, gs) * s[..., None] + b[..., None]).reshape(
                32, -1
            )
        else:
            m = nn.Linear(2048, 32, bias=False)
            m.weight = w
            ref = decode(*encode(w), mx.float32)
        proj = Linear(m, "sample")
        y = proj.forward(q, a, mx.float32)
        want = decode(q, a, mx.float32) @ ref.T
        err = mx.max(mx.abs(y - want)).item()
        assert err < 0.003, err
        if bits >= 5 and gs == 64:
            c = cpu(q, a, proj, 32)
            assert mx.max(mx.abs(c - want)).item() < 0.003
        if bits:
            proj.weight = mx.stack([u, u[::-1]])
            proj.scales = mx.stack([s, s[::-1]])
            proj.biases = mx.stack([b, b[::-1]])
            y = proj.forward(q, a, mx.float32, mx.array([[1, 0]] * 6), 2)
            assert (
                mx.max(mx.abs(y - mx.stack([want[:, ::-1], want], axis=1))).item()
                < 0.003
            )
        print(bits, gs, err)
