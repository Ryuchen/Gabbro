import mlx.core as mx

mx.random.seed(0)
q = mx.random.normal((1, 8, 4, 192))
k = mx.random.normal((1, 1, 2048, 192))
v = mx.random.normal((1, 1, 2048, 128))
mask = mx.triu(mx.full((4, 2048), float("-inf")), k=2045)
mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=192**-0.5, mask=mask))
