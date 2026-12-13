"""Private 32-lane kernels. Preserve D23's FP32 reduction order and causal masks."""


def variants(dst):
    s = (dst / "direct.h").read_text()
    assert s.count("threadgroup_barrier(") == 2
    s = (
        s.replace(
            "threadgroup int selected[BK];", "static_assert(WM == 1 && BK == 64);"
        )
        .replace(
            "for (int k = lane; k < BK; k += tgp_size) {",
            """int pairpos[2];
    STEEL_PRAGMA_UNROLL
    for(int e0=0;e0<2;++e0){
      const int k=2*lane+e0;""",
        )
        .replace("selected[k] = k_pos;", "pairpos[e0] = k_pos;")
        .replace("threadgroup_barrier(mem_flags::mem_threadgroup);", "")
    )
    s = (
        s.replace(
            "Stile.clear();",
            """int keypos[TK][2];
    STEEL_PRAGMA_UNROLL
    for(short j=0;j<TK;++j){
      STEEL_PRAGMA_UNROLL
      for(short e=0;e<2;++e)
        keypos[j][e]=simd_shuffle(pairpos[e],ushort(4*j+sn/2));
    }
    Stile.clear();""",
        )
        .replace("selected[8*j+sn+e]", "keypos[j][e]")
        .replace("selected[col_pos + e]", "keypos[j][e]")
        .replace(
            "int pos=selected[ik*8+sm];",
            """int ev=simd_shuffle(pairpos[0],ushort(4*ik+sm/2));
      int od=simd_shuffle(pairpos[1],ushort(4*ik+sm/2));
      int pos=(sm&1)?od:ev;""",
        )
    )
    assert "selected[" not in s

    def specialize(s):
        s = s.replace(
            "Stile.clear();",
            "bool full=simd_all(pairpos[0]>=0 && pairpos[1]>=0);\n    Stile.clear();",
        )
        for marker in ["for (short dd=0;", "for(short ik=0;"]:
            start = s.rindex("STEEL_PRAGMA_UNROLL", 0, s.index(marker))
            end = s.index("\n    }", s.index(marker)) + 6
            ref = s[start:end]
            assert "pos<0?" in ref
            opt = ref.replace("pos<0?T(0):", "").replace("max(pos,0)", "pos")
            s = (
                s[:start]
                + "if(full){\n"
                + opt
                + "\n    }else{\n"
                + ref
                + "\n    }"
                + s[end:]
            )
        return s

    def pack(s):
        return s.replace(
            """Vtile.frag_at(0,0)[0]=pos<0?T(0):base[j*8];
          Vtile.frag_at(0,0)[1]=pos<0?T(0):base[j*8+1];""",
            """packed_half2 vv=pos<0?packed_half2(0):*reinterpret_cast<const device packed_half2*>(base+j*8);
          Vtile.frag_at(0,0)[0]=vv[0];
          Vtile.frag_at(0,0)[1]=vv[1];""",
        )

    packed = pack(s)
    direct = (dst / "direct.h").read_text()
    unroll = "STEEL_PRAGMA_UNROLL\n    for (short dd=0;"
    assert unroll in direct
    partial = direct.replace(
        unroll, "#pragma clang loop unroll_count(4)\n    for (short dd=0;"
    )
    x = pack(direct)
    q = x.index("      STEEL_PRAGMA_UNROLL\n      for(short e=0;")
    end = x.index("      STEEL_PRAGMA_UNROLL", q + 1)
    both = (
        x[:q]
        + """      packed_half2 qq=*reinterpret_cast<const device packed_half2*>(q_base+sm*params->Q_strides[1]+dd+sn);
      Qtile.frag_at(0,0)[0]=qq[0];
      Qtile.frag_at(0,0)[1]=qq[1];
"""
        + x[end:]
    )
    assert packed != s
    for i, body in enumerate(
        (
            s,
            specialize(s),
            packed,
            x,
            both,
            partial,
            pack(partial),
            both.replace("threadgroup_barrier", "simdgroup_barrier"),
        ),
        66,
    ):
        (dst / f"shuffle{i}.h").write_text(
            body.replace("direct_qsa", f"shuffle{i}_qsa")
        )
