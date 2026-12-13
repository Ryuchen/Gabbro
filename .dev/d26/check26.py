import json

from micro23 import D, mx, use_extension


def main():
    use_extension()
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch as apply_compat,
    )

    apply_compat()
    from mlx_vlm.models.qwen4_exp import qsa_fast as q
    from split26 import split

    mx.random.seed(26)
    results = []
    for n in (2051, 4095, 8191, 16383, 32760):
        for m in (2, 3, 4, 8):
            x = mx.random.normal((1, 4, m, 128)).astype(mx.float16)
            k = mx.random.normal((1, (n + m) // 4, 128)).astype(mx.float16)

            def run(a, b, n=n):
                y = q.decode_block_selection_scores_masks(
                    a, b, head_dim=128, past_len=n, compress_ratio=4, block_topk=512
                )
                assert y is not None, q._DECODE_SELECT_FAILED
                return y

            with split(True, True) as s:
                run(x, k)
                run(x, mx.zeros_like(k))
            print(n, m, s)
            assert s["delta"] == 0 and s["hits"] == 2
            results.append(dict(past=n, rows=m, **s))
    (D / "results/d26/check.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
