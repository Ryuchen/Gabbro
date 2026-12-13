from contextlib import contextmanager
from functools import cache

import mlx.core as mx

from omlx.patches import live_rows

SCORE = """
    const uint row = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.x;
    const uint rows = uint(iq_shape[2]);
    const uint n = uint(pk_shape[1]);
    if (e >= n) return;
    float4 a = float4(0.0f);
    for(uint d=0; d<128; ++d) {
        const float k = float(pk[e*128+d]);
        float4 v;
        for(uint h=0;h<4;++h)
            v[h]=float(iq[(h*rows+row)*128+d]);
        a += k*v;
    }
    float total=0.0f;
    for(uint h=0;h<4;++h) {
        const float v=a[h];
        total=(metal::isnan(v)?v:(v>0.0f?v:0.0f))+total;
    }
    rank[row*n+e]=qsa_order_key(metal::precise::divide(total,divisor[0]));
"""


@cache
def kernels():
    from mlx_vlm.models.qwen4_exp import qsa_fast as q

    def make(name, inputs, out, source):
        return live_rows.kernel(
            row="int(threadgroup_position_in_grid.y)",
            rows=live_rows.grid_rows(1),
            name="d26_" + name,
            input_names=inputs,
            output_names=[out],
            source=source,
            header=q._DECODE_SELECT_HEADER,
            ensure_row_contiguous=True,
        )

    score = make("score", ["iq", "pk", "divisor"], "rank", SCORE)
    head = q._DECODE_SELECT_ROWS_PROLOGUE.split("    uint keys[PER];")[0]
    head = (
        head.replace("head_scores_shape[2]", "rank_shape[0]")
        .replace("head_scores_shape[3]", "rank_shape[1]")
        .replace("const float div = divisor[0];", "")
    )
    select = make(
        "select",
        ["rank", "past_len"],
        "masks",
        head
        + """
    uint keys[PER];
    for(uint j=0; j<PER; ++j) {
        const uint e=j*TG+tid;
        keys[j]=e<n ? rank[row*max_blocks+e] : 0u;
    }
    """
        + q._DECODE_SELECT_RADIX_CORE
        + q._DECODE_SELECT_ROWS_MASK_EPILOGUE,
    )
    fallback = make(
        "original",
        ["iq", "pk", "divisor", "past_len"],
        "masks",
        q._DECODE_SELECT_SCORES_ROWS_PROLOGUE
        + q._DECODE_SELECT_RADIX_CORE
        + q._DECODE_SELECT_ROWS_MASK_EPILOGUE,
    )
    return score, select, fallback


@contextmanager
def split(enabled=True, check=False):
    if not enabled:
        yield {}
        return
    from mlx_vlm.models.qwen4_exp import qsa_fast as q

    score, select, fallback = kernels()
    table = q._DECODE_SELECT_KERNELS
    name = "scores_mask_rows"
    old = table.get(name)
    stats = dict(hits=0, checked=0, delta=0)

    def launch(**kw):
        iq, pk, divisor, past = kw["inputs"]
        h, m, d = iq.shape[1:]
        n = pk.shape[1]
        if (h, d) != (4, 128) or iq.dtype != mx.float16 or n > 8192:
            return fallback(**kw)
        rank = score(
            inputs=[iq, pk, divisor],
            grid=((n + 31) // 32 * 32, m, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[mx.uint32],
        )[0]
        y = select(**dict(kw, inputs=[rank, past]))
        stats["hits"] += 1
        if check:
            ref = fallback(**kw)
            stats["checked"] += ref[0].size
            stats["delta"] += mx.sum(y[0] != ref[0]).item()
            return ref
        return y

    table[name] = launch
    try:
        yield stats
    finally:
        if old is None:
            table.pop(name, None)
        else:
            table[name] = old
