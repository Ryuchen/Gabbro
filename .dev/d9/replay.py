from functools import cache

from omlx.patches import qwen35_gdn_prework as p
from omlx.patches import qwen35_gdn_verify_fused as g


@cache
def kernel():
    src = p._qwen4_verify_step_source("uint(S)").replace("__STATES__", "")
    for key, extra in [
        (
            "tk[t * DK + lane * 4 + i] = l2;",
            "if (write_conv) replay_k[(t*HK+hk)*DK+lane*4+i] = l2;",
        ),
        (
            "tv[t * DV + lane * 4 + i] = activated[i];",
            "replay_v[(t*HV+hv)*DV+lane*4+i] = activated[i];",
        ),
        (
            "const T bv = proj[t * P + b_off + head];",
            "replay_b[t*HV+head] = bv; replay_a[t*HV+head] = proj[t * P + a_off + head];",
        ),
    ]:
        assert src.count(key) == 1
        src = src.replace(key, key + "\n" + extra)
    return p._qwen4_proj_kernel(
        "omlx_mixed_gdn_replay_v1",
        True,
        [
            "conv_state",
            "conv_w",
            "q_scale",
            "A_log",
            "dt_bias",
            "state_in",
            "norm_w",
            "eps",
        ],
        [
            "conv_out",
            "window",
            "state_out",
            "out",
            "replay_k",
            "replay_v",
            "replay_a",
            "replay_b",
        ],
        src,
    )


@cache
def launch(dtype, st, c, hk, hv, dk, dv):
    _, args = p._qwen4_verify_step_launch(
        1, 2, dtype, st, c, hk, hv, dk, dv, False, True
    )
    return dict(
        args,
        output_shapes=args["output_shapes"]
        + [(1, 2, hk, dk), (1, 2, hv, dv), (1, 2, hv), (1, 2, hv)],
        output_dtypes=args["output_dtypes"] + [dtype] * 4,
    )


def verify(layer, plan, x, c):
    proj, out, conv, scale, al, dt, norm, eps, hk, hv, dk, dv, _, _ = plan
    start = c[1]
    args = launch(x.dtype, start.dtype, c[0].shape[-1], hk, hv, dk, dv)
    co, window, final, gated, *rows = kernel()(
        inputs=[*proj(x), c[0], conv, scale, al, dt, start, norm, eps], **args
    )
    c.record_speculative_window(0, window, 3)
    c[0] = co
    g.record_replay(c, 1, layer, start, tuple(rows), 2, final)
    return out(gated)
