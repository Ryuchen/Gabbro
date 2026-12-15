// clang-format off
template <
    typename T,
    int BK,
    int DC,
    int GQA,
    int H_PAD,
    int D,
    int WM,
    typename IndexT,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * 32)]] void
shuffle67_qsa(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device IndexT* Topk [[buffer(3)]],
    device T* O [[buffer(4)]],
    const constant Qwen4QSASparseGQAParams* params [[buffer(5)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) { // clang-format on

  constexpr short kFragSize = 8;
  constexpr short padQ = 16 / sizeof(T);
  constexpr short padKV = 16 / sizeof(T);

  constexpr short LDQ = DC + padQ;
  constexpr short LD = DC + padKV;

  constexpr int kNWarps = WM;
  constexpr int TQ = H_PAD / (kNWarps * kFragSize);
  constexpr int TK = BK / kFragSize;
  constexpr int TDC = DC / kFragSize;
  constexpr int D_CHUNKS = D / DC;

  static_assert(GQA <= H_PAD, "Qwen GQA heads must fit the padded MMA tile.");
  static_assert(TQ == 1, "Qwen sparse GQA expects one query-head tile.");
  static_assert(H_PAD % (kNWarps * kFragSize) == 0,
                "Padded query heads must divide evenly across simdgroups.");
  static_assert(BK % kFragSize == 0, "BK must be a multiple of eight.");
  static_assert(DC % kFragSize == 0, "DC must be a multiple of eight.");
  static_assert(D % DC == 0, "Head dimension must divide DC.");

  constexpr int tgp_size = WM * 32;
  const int lane = int(simd_group_id * 32 + simd_lane_id);
  const int q_pos = int(tid.x);
  const int kv_head = int(tid.y);
  const int b = int(tid.z);

  static_assert(WM == 1 && BK == 64);

  using MMAFragAcc = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  MMATile<AccumType, TQ, 1, MMAFragAcc> Qtile;
  MMATile<AccumType, 1, TK, MMAFragAcc> Ktile;
  MMATile<AccumType, TQ, TK, MMAFragAcc> Stile;
  MMATile<AccumType, 1, 1, MMAFragAcc> Vtile;
  MMATile<AccumType, TQ, D_CHUNKS * TDC, MMAFragAcc> Otile;
  Otile.clear();

  const short2 simd_coord = MMAFragAcc::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short tm = kFragSize * TQ * simd_group_id;
  const AccumType scale = AccumType(params->scale * M_LOG2E_F);
  constexpr short rows_per_thread = decltype(Stile)::kRowsPerThread;
  AccumType max_score[rows_per_thread];
  AccumType sum_score[rows_per_thread] = {0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < rows_per_thread; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  const int query_head_base = kv_head * GQA;
  const device T *q_base = Q + size_t(b) * params->Q_strides[0] +
                           size_t(query_head_base) * params->Q_strides[1] +
                           size_t(q_pos) * params->Q_strides[2];
  const device T *k_base = K + size_t(b) * params->K_strides[0] +
                           size_t(kv_head) * params->K_strides[1];
  const device T *v_base = V + size_t(b) * params->V_strides[0] +
                           size_t(kv_head) * params->V_strides[1];
  const device IndexT *topk_base = Topk + size_t(b) * params->Topk_strides[0] +
                                   size_t(q_pos) * params->Topk_strides[2];

  const int q_abs = params->q_offset + q_pos;
  constexpr int kCompressRatio = 4;
  constexpr int kTail = kCompressRatio - 1;
  const int selected_tokens = params->topk * kCompressRatio + kTail;
  const int complete_blocks = (q_abs + 1) / kCompressRatio;
  const int valid_blocks = metal::min(params->topk, complete_blocks);
  // The causal tail keeps its own tile so skipping masked tiles preserves
  // the online softmax reduction order.
  const int block_tiles = (valid_blocks * kCompressRatio + BK - 1) / BK;
  const int n_tiles = block_tiles + ((q_abs + 1) % kCompressRatio != 0);

  for (int ktile = 0; ktile < n_tiles; ++ktile) {
    const int topk_off = ktile < block_tiles ? ktile * BK : params->topk * kCompressRatio;
    int pairpos[2];
    STEEL_PRAGMA_UNROLL
    for(int e0=0;e0<2;++e0){
      const int k=2*lane+e0;
      const int slot = topk_off + k;
      int k_pos = -1;
      if (slot < params->topk * kCompressRatio) {
        const int block_slot = slot / kCompressRatio;
        if (block_slot < valid_blocks) {
          const IndexT raw_block = topk_base[block_slot];
          const ulong candidate = ulong(raw_block) * ulong(kCompressRatio) +
                                  ulong(slot % kCompressRatio);
          if (candidate < ulong(params->kL) && candidate <= ulong(q_abs)) {
            k_pos = int(candidate);
          }
        }
      } else if (slot < selected_tokens) {
        const int tail_offset = slot - params->topk * kCompressRatio;
        const int candidate = complete_blocks * kCompressRatio + tail_offset;
        if (candidate < params->kL && candidate <= q_abs) {
          k_pos = candidate;
        }
      }
      pairpos[e0] = k_pos;
    }



    // Each lane reads its two columns of K directly. The second component
    // of K is the next key, not the next feature in the same row.
    int keypos[TK][2];
    STEEL_PRAGMA_UNROLL
    for(short j=0;j<TK;++j){
      STEEL_PRAGMA_UNROLL
      for(short e=0;e<2;++e)
        keypos[j][e]=simd_shuffle(pairpos[e],ushort(4*j+sn/2));
    }
    bool full=simd_all(pairpos[0]>=0 && pairpos[1]>=0);
    Stile.clear();
    if(full){
STEEL_PRAGMA_UNROLL
    for (short dd=0;dd<D;dd+=8) {
      STEEL_PRAGMA_UNROLL
      for(short e=0;e<2;++e)
        Qtile.frag_at(0,0)[e]=q_base[sm*params->Q_strides[1]+dd+sn+e];
      STEEL_PRAGMA_UNROLL
      for(short j=0;j<TK;++j){
        STEEL_PRAGMA_UNROLL
        for(short e=0;e<2;++e){
          int pos=keypos[j][e];
          Ktile.frag_at(0,j)[e]=k_base[pos*params->K_strides[2]+dd+sm];
        }
      }
      tile_matmad(Stile, Qtile, Ktile, Stile);
    }
    }else{
STEEL_PRAGMA_UNROLL
    for (short dd=0;dd<D;dd+=8) {
      STEEL_PRAGMA_UNROLL
      for(short e=0;e<2;++e)
        Qtile.frag_at(0,0)[e]=q_base[sm*params->Q_strides[1]+dd+sn+e];
      STEEL_PRAGMA_UNROLL
      for(short j=0;j<TK;++j){
        STEEL_PRAGMA_UNROLL
        for(short e=0;e<2;++e){
          int pos=keypos[j][e];
          Ktile.frag_at(0,j)[e]=pos<0?T(0):k_base[pos*params->K_strides[2]+dd+sm];
        }
      }
      tile_matmad(Stile, Qtile, Ktile, Stile);
    }
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
      Stile.elems()[i] *= scale;
    }
    {
      using stile_t = decltype(Stile);
      using selem_t = typename stile_t::elem_type;
      // A fully masked tile must contribute zero to the denominator even
      // when the running maximum is still finite_min.
      constexpr auto neg_inf = selem_t(-INFINITY);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; ++i) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; ++j) {
          const short col_pos = sn + j * stile_t::kFragCols;
          STEEL_PRAGMA_UNROLL
          for (short e = 0; e < stile_t::MMAFrag_t::kElemCols; ++e) {
            if (keypos[j][e] < 0) {
              Stile.frag_at(i, j)[e] = neg_inf;
            }
          }
        }
      }
    }

    AccumType new_max[rows_per_thread];
    AccumType factor[rows_per_thread];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < rows_per_thread; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<Qwen4SparseMaxOp>(new_max);
    Stile.template row_bin_op<Qwen4SparseExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < rows_per_thread; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    AccumType sum_score_tmp[rows_per_thread] = {0};
    Stile.template row_reduce<Qwen4SparseSumOp>(sum_score_tmp);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < rows_per_thread; ++i) {
      sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    }
    Otile.template row_bin_op<Qwen4SparseMulOp>(factor);


    if(full){
STEEL_PRAGMA_UNROLL
    for(short ik=0;ik<TK;++ik){
      int ev=simd_shuffle(pairpos[0],ushort(4*ik+sm/2));
      int od=simd_shuffle(pairpos[1],ushort(4*ik+sm/2));
      int pos=(sm&1)?od:ev;
      {
        const device T* base=v_base+pos*params->V_strides[2]+sn;
        STEEL_PRAGMA_UNROLL
        for(short j=0;j<D/8;++j){
          Vtile.frag_at(0,0)[0]=base[j*8];
          Vtile.frag_at(0,0)[1]=base[j*8+1];
          MMAFragAcc::mma(Otile.frag_at(0, j),Stile.frag_at(0,ik),
                          Vtile.frag_at(0,0),Otile.frag_at(0,j));
        }
      }
    }
    }else{
STEEL_PRAGMA_UNROLL
    for(short ik=0;ik<TK;++ik){
      int ev=simd_shuffle(pairpos[0],ushort(4*ik+sm/2));
      int od=simd_shuffle(pairpos[1],ushort(4*ik+sm/2));
      int pos=(sm&1)?od:ev;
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
    }

  }

  Otile.template row_bin_op<Qwen4SparseDivOp>(sum_score);
  device T *out = O + size_t(b) * params->O_strides[0] +
                  size_t(query_head_base + tm + sm) * params->O_strides[1] +
                  size_t(q_pos) * params->O_strides[2] + sn;
  const short rows_left = short(GQA - (tm + sm));
  if (rows_left > 0) {
    Otile.template store_safe<T, 1, 1>(out, params->O_strides[1],
                                       short2(D - sn, rows_left));
  }
}
