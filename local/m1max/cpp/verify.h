#pragma once
#include "weights.h"

// Adapted from oMLX qwen35_moe_routed_decode and the local D30 vec/prevec kernels.
// Keep the two contributions to each split 3-bit field in the original order.
namespace verify {
inline const string header=R"msl(

using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// swiglu(gate, up) of the compiled mlx-vlm activation: both rounded to T,
// silu(gate) = gate * sigmoid(gate), then times up, each op in T.
template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    for (int row = 0; row < RPS; row++) {
      T g = static_cast<T>(result[row]);
      T u = static_cast<T>(result[row + RPS]);
      T t = g * omlx_mlx_sigmoid<T>(g);
      yp[row] = t * u;
    }
  }
}

template<int bits,int group,bool precompute,typename T,int K,int NA,int NB>
METAL_FUNC void project(
    const device uint8_t* wa,const device T* sa,const device T* ba,size_t row_a,
    const device uint8_t* wb,const device T* sb,const device T* bb,size_t row_b,
    const device T* input,uint lane,thread float* result) {
  constexpr int width=bits==3?16:8;
  constexpr int stride=K*bits/8;
  static_assert(K%(32*width)==0 && group%width==0);
  for(int r=0;r<NA+NB;r++) result[r]=0;
  for(int start=0;start<K;start+=32*width){
    int col=start+int(lane)*width;
    auto x=input+col;
    float sum=0;
    float a[width];
    if constexpr(bits==3){
      for(int i=0;i<16;i+=8){
        sum+=float(x[i])+float(x[i+1])+float(x[i+2])+float(x[i+3])+
             float(x[i+4])+float(x[i+5])+float(x[i+6])+float(x[i+7]);
        a[i]=x[i]; a[i+1]=x[i+1]/8.f; a[i+2]=x[i+2]/64.f; a[i+3]=x[i+3]/2.f;
        a[i+4]=x[i+4]/16.f; a[i+5]=x[i+5]/128.f; a[i+6]=x[i+6]/4.f; a[i+7]=x[i+7]/32.f;
      }
    }else{
      for(int i=0;i<8;i++){a[i]=x[i];sum+=a[i];}
    }
    float coeff[20];
    if constexpr(precompute && bits==3){
    coeff[0]=a[0];
    coeff[1]=a[1];
    coeff[2]=a[2];
    coeff[3]=a[2];
    coeff[4]=(a[3] / 256.0f);
    coeff[5]=(a[4] / 256.0f);
    coeff[6]=(a[5] / 256.0f);
    coeff[7]=(a[5] * 256.0f);
    coeff[8]=a[6];
    coeff[9]=a[7];
    coeff[10]=(a[8] / 256.0f);
    coeff[11]=(a[9] / 256.0f);
    coeff[12]=(a[10] / 256.0f);
    coeff[13]=(a[10] * 256.0f);
    coeff[14]=a[11];
    coeff[15]=a[12];
    coeff[16]=a[13];
    coeff[17]=a[13];
    coeff[18]=(a[14] / 256.0f);
    coeff[19]=(a[15] / 256.0f);
    }
    for(int r=0;r<NA+NB;r++){
      bool first=r<NA;
      auto row=first?row_a+r:row_b+r-NA;
      auto p=(first?wa:wb)+row*stride+col*bits/8;
      auto index=row*(K/group)+col/group;
      float scale=(first?sa:sb)[index],bias=(first?ba:bb)[index];
      float dot=0;
      if constexpr(bits==3){
        const auto us=*((const device packed_ushort3*)p);
        if constexpr(precompute){
      dot+=half(ushort(us[0] & 0x0007u)) * coeff[0];
      dot+=half(ushort(us[0] & 0x0038u)) * coeff[1];
      dot+=half(ushort(us[0] & 0x00c0u)) * coeff[2];
      dot+=half(ushort(us[0] & 0x0100u)) * coeff[3];
      dot+=half(ushort(us[0] & 0x0e00u)) * coeff[4];
      dot+=half(ushort(us[0] & 0x7000u)) * coeff[5];
      dot+=half(ushort(us[0] & 0x8000u)) * coeff[6];
      dot+=half(ushort(us[1] & 0x0003u)) * coeff[7];
      dot+=half(ushort(us[1] & 0x001cu)) * coeff[8];
      dot+=half(ushort(us[1] & 0x00e0u)) * coeff[9];
      dot+=half(ushort(us[1] & 0x0700u)) * coeff[10];
      dot+=half(ushort(us[1] & 0x3800u)) * coeff[11];
      dot+=half(ushort(us[1] & 0xc000u)) * coeff[12];
      dot+=half(ushort(us[2] & 0x0001u)) * coeff[13];
      dot+=half(ushort(us[2] & 0x000eu)) * coeff[14];
      dot+=half(ushort(us[2] & 0x0070u)) * coeff[15];
      dot+=half(ushort(us[2] & 0x0080u)) * coeff[16];
      dot+=half(ushort(us[2] & 0x0300u)) * coeff[17];
      dot+=half(ushort(us[2] & 0x1c00u)) * coeff[18];
      dot+=half(ushort(us[2] & 0xe000u)) * coeff[19];
        }else{
      dot+=half(ushort(us[0] & 0x0007u)) * (a[0]);
      dot+=half(ushort(us[0] & 0x0038u)) * (a[1]);
      dot+=half(ushort(us[0] & 0x00c0u)) * (a[2]);
      dot+=half(ushort(us[0] & 0x0100u)) * (a[2]);
      dot+=half(ushort(us[0] & 0x0e00u)) * ((a[3] / 256.0f));
      dot+=half(ushort(us[0] & 0x7000u)) * ((a[4] / 256.0f));
      dot+=half(ushort(us[0] & 0x8000u)) * ((a[5] / 256.0f));
      dot+=half(ushort(us[1] & 0x0003u)) * ((a[5] * 256.0f));
      dot+=half(ushort(us[1] & 0x001cu)) * (a[6]);
      dot+=half(ushort(us[1] & 0x00e0u)) * (a[7]);
      dot+=half(ushort(us[1] & 0x0700u)) * ((a[8] / 256.0f));
      dot+=half(ushort(us[1] & 0x3800u)) * ((a[9] / 256.0f));
      dot+=half(ushort(us[1] & 0xc000u)) * ((a[10] / 256.0f));
      dot+=half(ushort(us[2] & 0x0001u)) * ((a[10] * 256.0f));
      dot+=half(ushort(us[2] & 0x000eu)) * (a[11]);
      dot+=half(ushort(us[2] & 0x0070u)) * (a[12]);
      dot+=half(ushort(us[2] & 0x0080u)) * (a[13]);
      dot+=half(ushort(us[2] & 0x0300u)) * (a[13]);
      dot+=half(ushort(us[2] & 0x1c00u)) * ((a[14] / 256.0f));
      dot+=half(ushort(us[2] & 0xe000u)) * ((a[15] / 256.0f));
        }
      }else{
        for(int i=0;i<8;i++) dot+=a[i]*p[i];
      }
      result[r]+=scale*dot+sum*bias;
    }
  }
  for(int r=0;r<NA+NB;r++) result[r]=simd_sum(result[r]);
}
)msl";
inline string code(string src,bool pre){
    for(auto name:{"rt","rd","st","sd","gt"}){
        string key=string(name)+"::qmv_rows<";
        string variant=name[0]=='r'?(pre?"3,64,true,":"3,64,false,"):
                       name[0]=='s'?"8,128,false,":"8,64,false,";
        for(auto pos=src.find(key);pos!=string::npos;pos=src.find(key))
            src.replace(pos,key.size(),"project<"+variant);
    }
    return src;
}
struct Kernels {
    mx::fast::CustomKernelFunction up,down;
    explicit Kernels(bool pre){
        string suffix=pre?"prevec":"vec";
        up=mx::fast::metal_kernel("m1_gate_"+suffix,
            {"x","w","scales","biases","rhs","sg_w","sg_s","sg_b","su_w","su_s","su_b",
             "g_w","g_s","g_b"},{"y"},code(R"msl(
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto rhs_row = rhs + window_row * TOPK;
    const auto y_row = y + window_row * (TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto y = y_row;

    if (b == 0) {
      // shared_expert_gate: MLX's qmv for its one output row. First in the
      // grid, so its serial K walk overlaps the expert blocks.
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0,
            (const device uint8_t*)g_w, g_s, g_b, 0,
            x, simd_lid, result);
        if (simd_lid == 0) {
          y[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row,
          x, simd_lid, result);
      swiglu_store<T, RPS>(result, y + TOPK * NI + out_row, simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;

    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(rhs[slot]);
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * NI + out_row, simd_lid);
    }
)msl",pre),header);
        down=mx::fast::metal_kernel("m1_down_"+suffix,
            {"x","w","scales","biases","sd_w","sd_s","sd_b","rhs","scores"},
            {"y"},code(R"msl(
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = int(tid.y) / M * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
    const auto x_row = x + window_row * (TOPK * K + KS + 1);
    const auto rhs_row = rhs + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * N;
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto scores = scores_row;
    const auto y = y_row;

    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          x + TOPK * K, simd_lid, result);
    } else

    {
      const size_t expert = size_t(rhs[slot]);
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          x + slot * K, simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      // fused_moe_combine's arithmetic: each product and each add rounds to
      // T; the k-sum is MLX's one-row col_reduce_small (lane j % 8 folds
      // rows j, j + 8 onto +0, then lanes 1..7 add onto lane 0 in order).
      const int h = out_row + int(simd_lid);
      T lane[8];
      for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
      }
      for (int j = 0; j < TOPK; ++j) {
        const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
      }
      T acc = lane[0];
      for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
      }
      T sg;
      if constexpr (metal::is_same<T, half>::value) {
        sg = omlx_mlx_sigmoid<T>(x[TOPK * K + KS]);
      } else {
        const float g = float(x[TOPK * K + KS]);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T sy = T(metal::precise::divide(1.0f, float(e)));
        sg = g < 0.0f ? sy : T(1.0f - float(sy));
      }
      const T sh = T(float(sg) * float(part[TOPK * RPS + int(simd_lid)]));
      y[h] = T(float(acc) + float(sh));
    }
    }
)msl",pre),header);
    }
};
inline A window(const Weights& weights,const string& p,const A& x,const A& idx,const A& scores){
    static Kernels vec(false),prevec(true);
    int m=x.shape(0);
    auto& k=m==4?prevec:vec;
    auto add=[&](vector<A>& args,string prefix,int bits,int group,int width,int outputs){
        auto name=p+prefix;
        auto& w=weights.at(name+".weight");
        auto& s=weights.at(name+".scales");
        auto& b=weights.at(name+".biases");
        if(weights.formats.at(name)!=pair(group,bits) || w.dtype()!=mx::uint32 ||
           s.dtype()!=mx::float16 || b.dtype()!=mx::float16 ||
           w.size()!=size_t(outputs)*width*bits/32 || s.size()!=size_t(outputs)*width/group ||
           s.shape()!=b.shape()) throw runtime_error("Unexpected projection layout "+name);
        args.insert(args.end(),{w,s,b});
    };
    vector<A> args{x};
    add(args,"switch_mlp.gate_up",3,64,2048,256*1024);
    args.push_back(idx);
    add(args,"shared_expert.gate_proj",8,128,2048,512);
    add(args,"shared_expert.up_proj",8,128,2048,512);
    add(args,"shared_expert_gate",8,64,2048,1);
    auto h=k.up(args,{{m,4609}},{mx::float16},{32,2*1153*m,1},{32,2,1},
        {{"T",mx::float16},{"K",2048},{"NI",512},{"NS",512},{"RPS",2},{"NSG",2},{"TOPK",8},{"M",m}},
        nullopt,false,{}).at(0);
    args={h};
    add(args,"switch_mlp.down_proj",3,64,512,256*2048);
    add(args,"shared_expert.down_proj",8,128,512,2048);
    args.insert(args.end(),{idx,scores});
    int rps=m==1?2:4;
    return k.down(args,{{m,2048}},{mx::float16},{32,9*2048/rps*m,1},{32,9,1},
        {{"T",mx::float16},{"K",512},{"KS",512},{"N",2048},{"TOPK",8},{"NPART",9},{"RPS",rps},{"M",m}},
        nullopt,false,{}).at(0);
}
}
