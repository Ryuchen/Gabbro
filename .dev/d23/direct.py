"""Generate a private single-SIMD, register-fed QSA variant with the original reduction order."""


def generate(src, dst):
    orig = (src / "steel_sparse_gqa_attention.h").read_text()
    h = orig[orig.index("// clang-format off") :].replace(
        "qwen4_qsa_sparse_gqa_attention", "direct_qsa"
    )
    h = h[: h.index("  threadgroup T Qs")] + h[h.index("  threadgroup int selected") :]
    h = (
        h[: h.index("  const short Qs_offset")]
        + h[h.index("  const AccumType scale") :]
    )
    h = (
        h[: h.index("    Stile.clear()")]
        + """
    // Each lane reads its two columns of K directly. The second component
    // of K is the next key, not the next feature in the same row.
    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short dd=0;dd<D;dd+=8) {
      STEEL_PRAGMA_UNROLL
      for(short e=0;e<2;++e)
        Qtile.frag_at(0,0)[e]=q_base[sm*params->Q_strides[1]+dd+sn+e];
      STEEL_PRAGMA_UNROLL
      for(short j=0;j<TK;++j){
        STEEL_PRAGMA_UNROLL
        for(short e=0;e<2;++e){
          int pos=selected[8*j+sn+e];
          Ktile.frag_at(0,j)[e]=pos<0?T(0):k_base[pos*params->K_strides[2]+dd+sm];
        }
      }
      tile_matmad(Stile, Qtile, Ktile, Stile);
    }
"""
        + h[
            h.index(
                "    STEEL_PRAGMA_UNROLL\n    for (short i = 0; i < decltype(Stile)"
            ) :
        ]
    )
    h = (
        h[: h.index("    STEEL_PRAGMA_UNROLL\n    for (short vchunk")]
        + """
    STEEL_PRAGMA_UNROLL
    for(short ik=0;ik<TK;++ik){
      int pos=selected[ik*8+sm];
      {
        const device T* base=v_base+max(pos,0)*params->V_strides[2]+sn;
        STEEL_PRAGMA_UNROLL
        for(short j=0;j<D/8;++j){
          Vtile.frag_at(0,0)[0]=pos<0?T(0):base[j*8];
          Vtile.frag_at(0,0)[1]=pos<0?T(0):base[j*8+1];
          MMAFragAcc::mma(Otile.frag_at(0, j),Stile.frag_at(0,ik),
                          Vtile.frag_at(0,0),Otile.frag_at(0,j));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

"""
        + h[h.index("  Otile.template row_bin_op<Qwen4SparseDivOp>") :]
    )
    (dst / "direct.h").write_text(h)
