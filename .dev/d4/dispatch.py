def prepare():
    pass


def switch(e, routing):
    from mlx_vlm.models.qwen4_exp import language

    assert language._EAGER_DISPATCH
    warm, every = map(int, routing.split("x"))
    language._EAGER_DISPATCH_WARMUP = warm
    language._EAGER_DISPATCH_EVERY = every


def audit(e, v):
    from mlx_vlm.models.qwen4_exp import language

    print(
        "dispatch",
        v,
        language.__file__,
        language._EAGER_DISPATCH_WARMUP,
        language._EAGER_DISPATCH_EVERY,
    )
