#pragma once
#include "weights.h"
#include "metal_plan.h"

// Adapted from oMLX qwen35_moe_routed_decode and the local D30 vec/prevec kernels.
// Keep the two contributions to each split 3-bit field in the original order.
namespace verify {
// Adapted from oMLX qwen35_moe_router.py. Match MLX's two 128-value
// reductions before ranking the rounded FP16 probabilities by value and ID.
inline const string route_body=R"metal(
        uint row=threadgroup_position_in_grid.y,lane=thread_index_in_simdgroup;
        float values[8],peak=-INFINITY;
        for(uint i=0;i<8;i++){
            values[i]=float(logits[256*row+128*(i/4)+4*lane+i%4]);
            peak=max(peak,values[i]);
        }
        peak=simd_max(peak);
        float total=0;
        for(uint group=0;group<2;group++){
            float partial=0;
            for(uint j=4*group;j<4*group+4;j++){
                values[j]=metal::fast::exp(values[j]-peak);
                partial+=values[j];
            }
            total+=simd_sum(partial);
        }
        uint keys[8];
        for(uint i=0;i<8;i++){
            half p=half(values[i]*(1.f/total));
            uint expert=128*(i/4)+4*lane+i%4;
            keys[i]=((uint(as_type<ushort>(p))+1)<<8)|expert;
        }
        uint chosen[8];
        half sum=0;
        for(uint j=0;j<8;j++){
            uint best=0;
            for(uint i=0;i<8;i++) best=max(best,keys[i]);
            uint winner=simd_max(best);
            for(uint i=0;i<8;i++) if(keys[i]==winner) keys[i]=0;
            chosen[j]=winner;
        }
        if(lane==0){
            for(int j=7;j>=0;j--) sum+=as_type<half>(ushort((chosen[j]>>8)-1));
            for(uint j=0;j<8;j++){
                uint key=chosen[7-j];
                indices[row*8+j]=key&255;
                scores[row*8+j]=as_type<half>(ushort((key>>8)-1))/sum;
            }
        }
    )metal";
inline const string selector=R"msl(
    using namespace metal;
    kernel void select_eight(device const half* logits,device uint* indices,device half* scores,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
)msl"+route_body+"}\n";

inline pair<A,A> route(const A& logits){
    static auto kernel=native::Library("#include <metal_stdlib>\n"+selector).pipeline("select_eight");
    int n=logits.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {kernel,{1,size_t(n),1},{32,1,1},{native::in(0),native::out(0),native::out(1)}}
    },initializer_list<size_t>{});
    auto result=A::make_arrays({{n,8},{n,8}},{mx::uint32,mx::float16},plan,{mx::contiguous(logits)});
    return {result[0],result[1]};
}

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

template<int bits,int group,bool precompute,typename T,int K,int NA,int NB,typename F>
METAL_FUNC void project(
    const device uint8_t* wa,const device T* sa,const device T* ba,size_t row_a,
    const device uint8_t* wb,const device T* sb,const device T* bb,size_t row_b,
    const device T* input,uint lane,thread F* result,const device T* other=nullptr) {
  constexpr int width=bits==8?8:16;
  constexpr int stride=K*bits/8;
  static_assert(K%(32*width)==0 && group%width==0);
  for(int r=0;r<NA+NB;r++) result[r]=0;
  for(int start=0;start<K;start+=32*width){
    int col=start+int(lane)*width;
    F x[width];
    for(int i=0;i<width;i++){
      if constexpr(metal::is_same<F,float2>::value) x[i]=float2(input[col+i],other[col+i]);
      else x[i]=input[col+i];
    }
    F sum=0;
    F a[width];
    if constexpr(bits==3){
      for(int i=0;i<16;i+=8){
        sum+=x[i]+x[i+1]+x[i+2]+x[i+3]+
             x[i+4]+x[i+5]+x[i+6]+x[i+7];
        a[i]=x[i]; a[i+1]=x[i+1]/8.f; a[i+2]=x[i+2]/64.f; a[i+3]=x[i+3]/2.f;
        a[i+4]=x[i+4]/16.f; a[i+5]=x[i+5]/128.f; a[i+6]=x[i+6]/4.f; a[i+7]=x[i+7]/32.f;
      }
    }else if constexpr(bits==4){
      for(int i=0;i<16;i+=4){
        sum+=x[i]+x[i+1]+x[i+2]+x[i+3];
        a[i]=x[i]; a[i+1]=x[i+1]/16.f; a[i+2]=x[i+2]/256.f; a[i+3]=x[i+3]/4096.f;
      }
    }else{
      for(int i=0;i<8;i++){a[i]=x[i];sum+=a[i];}
    }
    F coeff[20];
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
      F dot=0;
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
      }else if constexpr(bits==4){
        const auto words=(const device ushort*)p;
        for(int i=0;i<4;i++){
          ushort v=words[i];
          dot+=a[4*i]*float(v&15)+a[4*i+1]*float(v&240)+
               a[4*i+2]*float(v&3840)+a[4*i+3]*float(v&61440);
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
inline string code(string src,bool pre,int bits=3){
    for(auto name:{"rt","rd","st","sd","gt"}){
        string key=string(name)+"::qmv_rows<";
        string variant=name[0]=='r'?(bits==4?"4,64,false,":pre?"3,64,true,":"3,64,false,"):
                       name[0]=='s'?"8,128,false,":"8,64,false,";
        for(auto pos=src.find(key);pos!=string::npos;pos=src.find(key))
            src.replace(pos,key.size(),"project<"+variant);
    }
    return src;
}
inline const string up_body=R"msl(
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    // Each SIMD group projects one shared expert channel across the window.
    // Reuse both weight vectors without reordering a token's FP32 reduction.
    constexpr int SHARED = NS / NSG;
    const int block = int(threadgroup_position_in_grid.y);
    if constexpr (SHARE) {
      if (block >= M && block < M + SHARED) {
        const int row = (block - M) * NSG + int(simd_gid);
        float gate[M]={}, up[M]={};
        for(int start=0; start<K; start+=256){
          int col=start+int(simd_lid)*8;
          auto wg=(const device uchar*)sg_w+row*K+col;
          auto wu=(const device uchar*)su_w+row*K+col;
          int group=row*(K/128)+col/128;
          float gs=sg_s[group],gb=sg_b[group],us=su_s[group],ub=su_b[group];
          float g[8],u[8];
          for(int i=0;i<8;i++){g[i]=wg[i];u[i]=wu[i];}
          for(int t=0;t<M;t++){
            float sum=0,dg=0,du=0;
            for(int i=0;i<8;i++){
              float a=x[t*K+col+i];
              sum+=a;
              dg+=a*g[i];
              du+=a*u[i];
            }
            gate[t]+=gs*dg+sum*gb;
            up[t]+=us*du+sum*ub;
          }
        }
        for(int t=0;t<M;t++){
          float pair[2]={simd_sum(gate[t]),simd_sum(up[t])};
          swiglu_store<T,1>(pair,y+t*(TOPK*NI+NS+1)+TOPK*NI+row,simd_lid);
        }
        return;
      }
    }
    const int routed = SHARE && block>=M ? block-SHARED : block;
    const int window_row = routed % M;
    int b = routed / M;
    if constexpr (SHARE) {if (b) b+=NS/ROWS;}
    float result[2 * RPS];
    const auto routes=rhs; const auto inputs=x; const auto outputs=y;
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
    if constexpr (SHARE) {
      // Pair consecutive occurrences of each expert. The two original
      // slots own disjoint channels and each writes both token rows.
      uint pos=window_row*TOPK+slot;
      uint matches=simd_sum((simd_lid<M*TOPK && routes[min(simd_lid,uint(M*TOPK-1))]==expert)
                             ? 1u<<simd_lid : 0u);
      uint lower=matches & ((1u<<pos)-1);
      bool second=popcount(lower)&1;
      uint rest=matches & ~lower & ~(1u<<pos);
      if(second || rest){
        uint peer=second?31-clz(lower):ctz(rest);
        int row=out_row+int(second);
        float2 pair[2];
        rt::qmv_rows<T,K,1,1>(
          (const device uint8_t*)w,scales,biases,expert*(2*NI)+row,
          (const device uint8_t*)w,scales,biases,expert*(2*NI)+NI+row,
          x,simd_lid,pair,inputs+(peer/TOPK)*K);
        float a[2]={pair[0].x,pair[1].x},b[2]={pair[0].y,pair[1].y};
        swiglu_store<T,1>(a,y+slot*NI+row,simd_lid);
        swiglu_store<T,1>(b,outputs+(peer/TOPK)*(TOPK*NI+NS+1)+(peer%TOPK)*NI+row,simd_lid);
        return;
      }
    }
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * NI + out_row, simd_lid);
    }
)msl";
inline const string down_body=R"msl(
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
)msl";
struct Kernels {
    mx::fast::CustomKernelFunction up,down;
    explicit Kernels(bool pre){
        string suffix=pre?"prevec":"vec";
        up=mx::fast::metal_kernel("m1_gate_"+suffix,
            {"x","w","scales","biases","rhs","sg_w","sg_s","sg_b","su_w","su_s","su_b",
             "g_w","g_s","g_b"},{"y"},code(up_body,pre),header);
        down=mx::fast::metal_kernel("m1_down_"+suffix,
            {"x","w","scales","biases","sd_w","sd_s","sd_b","rhs","scores"},
            {"y"},code(down_body,pre),header);
    }
};
inline vector<A> expert_inputs(const Weights& weights,const string& p,const A& x,int routed_bits=3){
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
    add(args,"switch_mlp.gate_up",routed_bits,64,2048,256*1024);
    add(args,"shared_expert.gate_proj",8,128,2048,512);
    add(args,"shared_expert.up_proj",8,128,2048,512);
    add(args,"shared_expert_gate",8,64,2048,1);
    add(args,"switch_mlp.down_proj",routed_bits,64,512,256*2048);
    add(args,"shared_expert.down_proj",8,128,512,2048);
    return args;
}
inline int gate_blocks(int m,bool share){
    return m+(share?512/2:m*512/4)+m*8*512/4;
}
inline A window(const Weights& weights,const string& p,const A& x,const A& idx,const A& scores,bool share){
    static Kernels vec(false),prevec(true);
    int m=x.shape(0);
    auto& k=m==4?prevec:vec;
    auto inputs=expert_inputs(weights,p,x);
    vector<A> args(inputs.begin(),inputs.begin()+13);
    args.insert(args.begin()+4,idx);
    // M gate blocks, shared channels, then 8 routed experts per token.
    int blocks=gate_blocks(m,share);
    auto h=k.up(args,{{m,4609}},{mx::float16},{32,2*blocks,1},{32,2,1},
        {{"T",mx::float16},{"K",2048},{"NI",512},{"NS",512},{"RPS",2},{"NSG",2},{"SHARE",int(share)},{"TOPK",8},{"M",m}},
        nullopt,false,{}).at(0);
    args={h};
    args.insert(args.end(),inputs.begin()+13,inputs.end());
    args.insert(args.end(),{idx,scores});
    int rps=m==1?2:4;
    return k.down(args,{{m,2048}},{mx::float16},{32,9*2048/rps*m,1},{32,9,1},
        {{"T",mx::float16},{"K",512},{"KS",512},{"N",2048},{"TOPK",8},{"NPART",9},{"RPS",rps},{"M",m}},
        nullopt,false,{}).at(0);
}
}

namespace native {
inline A router(const A& x,const A& weight){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=x.shape(0);
    auto& plan=plans.at(n-1);
    if(!plan){
        static auto kernel=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void router_gemv(device const half* x,device const half* weights,device half* y,
            uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint simd [[simdgroup_index_in_threadgroup]]){
            uint row=group.x*16+simd*4;
            float acc[4]={};
            for(uint k=lane*4;k<2048;k+=128){
                for(uint j=0;j<4;j++){
                    float a=x[group.y*2048+k+j];
                    for(uint r=0;r<4;r++) acc[r]+=a*float(weights[(row+r)*2048+k+j]);
                }
            }
            for(uint r=0;r<4;r++){
                for(uint step=16;step;step/=2) acc[r]+=simd_shuffle_down(acc[r],step);
                if(!lane) y[group.y*256+row+r]=half(acc[r]);
            }
        })msl").pipeline("router_gemv");
        plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{16,size_t(n),1},{128,1,1},{in(0),in(1),out(0)}}
        },initializer_list<size_t>{});
    }
    return A({n,256},mx::float16,plan,{x,weight});
}


// M1 Max multirow routing folds 16 contiguous K partitions in FP32.
// The single-row GEMV uses a different reduction tree.
inline A draft_router(const A& x,const A& weight){
    if(x.shape(0)==1) return router(x,weight);
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void draft_router(device const half* x,device const half* w,device const uint& n,
        device half* y,uint tile [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],uint p [[simdgroup_index_in_threadgroup]]){
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        threadgroup float2 partials[512];
        {
            auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
            for(uint k=p*128;k<(p+1)*128;k+=8){
                simdgroup_float8x8 a,b;
                for(uint j=0;j<2;j++){
                    a.thread_elements()[j]=r<n?float(x[r*2048+k+c+j]):0.f;
                    b.thread_elements()[j]=float(w[(tile*8+c+j)*2048+k+r]);
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
            partials[p*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!p && r<n){
            float2 sum=0;
            for(uint i=0;i<16;i++) sum+=partials[i*32+lane];
            for(uint j=0;j<2;j++) y[r*256+tile*8+c+j]=half(sum[j]);
        }
    })msl").pipeline("draft_router");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{32,1,1},{512,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A({x.shape(0),256},mx::float16,plan,{x,weight,A(x.shape(0))});
}

template<int Bits=3>
inline A experts(const Weights& w,const string& prefix,const A& x,const A& logits){
    int n=x.shape(0);
    static thread_local shared_ptr<Plan> plans[4];
    auto& plan=plans[n-1];
    if(!plan){
        Library lib("#include <metal_stdlib>\n"+verify::header+
            "constant constexpr int M="+to_string(n)+R"msl(;
            using T=half;
            )msl"+verify::selector+R"msl(
            kernel void expert_gate(device const half* x,device const uint* w,
                device const half* scales,device const half* biases,device const uint* rhs,
                device const uint* sg_w,device const half* sg_s,device const half* sg_b,
                device const uint* su_w,device const half* su_s,device const half* su_b,
                device const uint* g_w,device const half* g_s,device const half* g_b,device half* y,
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
                constexpr int K=2048,NI=512,NS=512,RPS=2,NSG=2,TOPK=8;
                constexpr bool SHARE=M>1;
            )msl"+verify::code(verify::up_body,n==4,Bits)+R"msl(
            }
            kernel void expert_down(device const half* x,device const uint* w,
                device const half* scales,device const half* biases,device const uint* sd_w,
                device const half* sd_s,device const half* sd_b,device const uint* rhs,
                device const half* scores,device half* y,
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
                constexpr int K=512,KS=512,N=2048,TOPK=8,NPART=9,RPS=M==1?2:4;
            )msl"+verify::code(verify::down_body,n==4,Bits)+"}");
        size_t rows=n,blocks=verify::gate_blocks(n,n>1);
        plan=make_shared<Plan>(vector<Dispatch>{
            {lib.pipeline("select_eight"),{1,rows,1},{32,1,1},{in(19),tmp(0),tmp(1)}},
            {lib.pipeline("expert_gate"),{1,blocks,1},{32,2,1},
                {in(0),in(1),in(2),in(3),tmp(0),in(4),in(5),in(6),in(7),in(8),in(9),in(10),in(11),in(12),tmp(2)}},
            {lib.pipeline("expert_down"),{1,2048*rows/(n==1?2:4),1},{32,9,1},
                {tmp(2),in(13),in(14),in(15),in(16),in(17),in(18),tmp(0),tmp(1),out(0)}}
        },initializer_list<size_t>{rows*8*4,rows*8*2,rows*4609*2});
    }
    auto inputs=verify::expert_inputs(w,prefix,x,Bits);
    inputs.push_back(logits);
    return A({n,2048},mx::float16,plan,std::move(inputs));
}
}
