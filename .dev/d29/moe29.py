"""Interleave stripes from all eight slots, preserving original top-k order in memory."""

from functools import cache
from unittest.mock import patch

from omlx.patches import qwen35_moe_routed_decode as rd


def source(stripe):
    assert stripe in (1, 2, 4, 8, 16)
    body = rd._GATE_UP_ROUTED
    return (
        body[: body.index("const int slot")]
        + f"""
    constexpr int stripe = {stripe};
    static_assert(NI % (ROWS * stripe)==0);
    const int slot = (b / stripe) % TOPK;
    const int block = b / (stripe * TOPK) * stripe + b % stripe;
    const int out_row = block * ROWS + int(simd_gid) * RPS;
    """
        + body[body.index("const size_t expert") :]
    )


@cache
def kernel(stripe):
    orig = rd._name
    with (
        patch.object(rd, "_GATE_UP_ROUTED", source(stripe)),
        patch.object(rd, "_name", lambda f: "d29_s" + str(stripe) + "_" + orig(f)),
    ):
        return rd._gate_up_window_kernel.__wrapped__(
            rd._Format(3, 64, True, word_loads=True),
            rd._Format(8, 128, True),
            rd._Format(8, 64, True),
        )


def convert(p, k):
    return p if k == "base" else p._replace(window_gate_up_kernel=kernel(int(k)))


def pair_body():
    s = rd._ROWS
    s = (
        s[: s.index("  if (!FAST)")]
        + s[s.rindex("  for (int row = 0; row < NA + NB; row++)") :]
    )
    s = s.replace("void qmv_rows(", "void qmv_pair(").replace(
        "    uint simd_lid,", "    const device T* other, uint simd_lid,"
    )
    s = s.replace(
        "  float x_thread[VALUES_PER_THREAD];",
        """  static_assert(FAST && K % BLOCK_SIZE == 0);
  other+=int(simd_lid)*VALUES_PER_THREAD;
  float x_thread[VALUES_PER_THREAD],x2[VALUES_PER_THREAD];""",
    )
    s = s.replace("    result[row] = 0;", "    result[row] = result[row+NA+NB] = 0;")
    s = s.replace(
        "    float sum = load_vector<T>(x, x_thread);",
        """    float sum = load_vector<T>(x, x_thread);
    float sum2= load_vector<T>(other,x2);""",
    )
    s = s.replace(
        "      result[row] += __FULL_DOT__;",
        """      result[row] += qdot3_words(wl,x_thread,s,b,sum);
      result[row+NA+NB] += qdot3_words(wl,x2,s,b,sum2);""",
    ).replace("    x += BLOCK_SIZE;", "    x += BLOCK_SIZE; other += BLOCK_SIZE;")
    return s.replace(
        "    result[row] = simd_sum(result[row]);",
        """    result[row] = simd_sum(result[row]);
    result[row+NA+NB] = simd_sum(result[row+NA+NB]);""",
    )


@cache
def pair_kernel(kind):
    q = rd._Format(3, 64, True, word_loads=True)
    s = rd._Format(8, 128, True)
    g = rd._Format(8, 64, True)
    header = (
        rd._COMMON
        + rd._format_header("rt", q)
        + "namespace rt {\n"
        + pair_body()
        + "\n}\n"
        + rd._format_header("st", s)
        + rd._format_header("gt", g)
    )
    head = rd._GATE_UP_WINDOW_HEAD.replace(
        "    const auto x_row",
        """    const int peer=window_row^1;
    const auto all_ids=rhs;
    const auto all_x=x;
    const auto all_y=y;
    const auto x_row""",
    ).replace("float result[2 * RPS];", "float result[4 * RPS];")
    routed = rd._GATE_UP_ROUTED
    lookup = """int mate=-1;
    if(peer<valid){
      for(int i=0;i<TOPK;++i){
        if(all_ids[peer*TOPK+i]==expert) mate=i;
      }
    }"""
    if kind == "same":
        lookup = """int mate=peer<valid && all_ids[peer*TOPK+slot]==expert?slot:-1;"""
    block = routed[routed.index("rt::qmv_rows") :]
    fused = block.replace("qmv_rows", "qmv_pair").replace(
        "x, simd_lid, result", "x, all_x+peer*K, simd_lid, result"
    )
    combined = (
        routed[: routed.index("rt::qmv_rows")]
        + lookup
        + """
    if(mate>=0) {
      if(peer<window_row)return;
      """
        + fused
        + """
      swiglu_store<T,RPS>(result+2*RPS,all_y+peer*(TOPK*NI+NS+1)+mate*NI+out_row,simd_lid);
      return;
    }
    """
        + block
    )
    text = head + rd._GATE_UP_SHARED + combined + "\n    }\n"
    return rd.live_rows.kernel(
        name="d29_pair_" + kind,
        rows=rd.live_rows.template_rows("M"),
        input_names=[
            "x",
            "w",
            "scales",
            "biases",
            "rhs",
            "sg_w",
            "sg_s",
            "sg_b",
            "su_w",
            "su_s",
            "su_b",
            "g_w",
            "g_s",
            "g_b",
        ],
        output_names=["y"],
        header=header,
        source="constexpr int valid=M;\n" + text,
        live_source="const int valid=int(live_row_count[0]); if(int(threadgroup_position_in_grid.y)%M>=valid)return;\n"
        + text,
    )


def paired(p, k):
    return p if k == "base" else p._replace(window_gate_up_kernel=pair_kernel(k))
