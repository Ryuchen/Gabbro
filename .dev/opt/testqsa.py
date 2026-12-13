from kernels import mx, fast, hashlib, np, time, statistics

for dtype in (mx.float16, mx.bfloat16):
    for h in (16, 24):
        for length, off in [(103, 0), (99, 2067), (105, 8088)]:
            klen = length + off
            q, k, v = [
                mx.random.normal(shape).astype(dtype).transpose(0, 2, 1, 3)
                for shape in [(1, length, h, 256)] + [(1, klen, 2, 256)] * 2
            ]
            ids = mx.argsort(
                mx.random.uniform(shape=(1, 1, length, max(512, klen // 4))), axis=-1
            )[..., :512].astype(mx.uint32)
            mx.eval(q, k, v, ids)
            for bk, dc in [(64, 64), (128, 32), (128, 64), (256, 32)]:
                y = fast.sparse_gqa_attention(
                    q, k, v, ids, 256**-0.5, off, key_tile=bk, dimension_tile=dc
                )
                print(
                    dtype,
                    h,
                    length,
                    off,
                    bk,
                    dc,
                    hashlib.sha256(np.asarray(y.view(mx.uint16)).tobytes()).hexdigest(),
                )
