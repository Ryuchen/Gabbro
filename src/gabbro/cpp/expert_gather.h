#pragma once
#include "prompt_gemm.h"

namespace native {
inline const string expert_sigmoid=R"msl(

using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U gabbro_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

)msl";
inline A expert_swiglu(const A& gate,const optional<A>& up=nullopt){
    static auto lib=Library("#include <metal_stdlib>\n"+expert_sigmoid+R"msl(
    inline half4 activate(half4 g,half4 u){
        half4 result;
        for(uint i=0;i<4;i++){
            half t=g[i]*gabbro_mlx_sigmoid(g[i]);
            result[i]=t*u[i];
        }
        return result;
    }
    kernel void packed_swiglu(device const half4* pair,device half4* result,
                              uint i [[thread_position_in_grid]]){
        uint base=i+(i/128)*128;
        result[i]=activate(pair[base],pair[base+128]);
    }
    kernel void shared_swiglu(device const half4* g,device const half4* u,device half4* result,
                              uint i [[thread_position_in_grid]]){
        result[i]=activate(g[i],u[i]);
    })msl");
    static auto packed=lib.pipeline("packed_swiglu"),separate=lib.pipeline("shared_swiglu");
    auto shape=gate.shape();
    shape.back()=512;
    vector<A> inputs={gbr::contiguous(gate)};
    vector<Binding> bindings={in(0)};
    if(up){
        inputs.push_back(gbr::contiguous(*up));
        bindings.push_back(in(1));
    }
    bindings.push_back(out(0));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {up?separate:packed,{gate.size()/gate.shape(-1),1,1},{128,1,1},bindings}
    },initializer_list<size_t>{});
    return A(shape,gbr::float16,plan,inputs);
}

inline A mix_experts(const A& routed,const A& shared,const A& gate){
    static auto kernel=Library("#include <metal_stdlib>\n"+expert_sigmoid+R"msl(
    kernel void mix_experts(device const half4* routed,device const half4* shared,
                            device const half* gate,device half4* result,
                            uint i [[thread_position_in_grid]]){
        half scale=gabbro_mlx_sigmoid(gate[i/512]);
        half4 weighted=scale*shared[i];
        result[i]=routed[i]+weighted;
    })msl").pipeline("mix_experts");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(routed.shape(0))*2,1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(routed.shape(),gbr::float16,plan,{routed,gbr::contiguous(shared),gbr::contiguous(gate)});
}

// Shared with the D30 vec/prevec kernels. Preserve the order of the two
// contributions to fields split across byte boundaries.
inline const string expert_dot=R"msl(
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
        const auto words=*(const device ushort4*)p;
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

inline A expert_rows(const A& x,const A& ids,const A& tokens,const A& packed,const A& scales,const A& biases,int bits){
    int k=x.shape(-1),n=packed.shape(1),rows=ids.size();
    static thread_local map<array<int,4>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[{k,n,bits,int(ids.ndim())}];
    if(!pipe){
        Library lib("#include <metal_stdlib>\nusing namespace metal;\n"+expert_dot+
            "constant constexpr int K="+to_string(k)+",N="+to_string(n)+",BITS="+to_string(bits)+",RANK="+to_string(ids.ndim())+R"msl(;
        kernel void expert_rows(device const half* x,device const uint* ids,device const uchar* w,
            device const half* scales,device const half* biases,device const uint* tokens,device half* y,
            uint3 tile [[threadgroup_position_in_grid]],uint warp [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]){
            uint col=tile.x*8+warp*4;
            uint row=tile.y;
            if constexpr(K==2048) row=RANK==1?tokens[tile.y]:tile.y/8;
            float acc[4];
            project<BITS,64,false,half,K,4,0,float>(w,scales,biases,ids[tile.y]*N+col,
                w,scales,biases,0,x+row*K,lane,acc);
            if(!lane) for(uint i=0;i<4;i++) y[tile.y*N+col+i]=half(acc[i]);
        })msl");
        pipe=lib.pipeline("expert_rows");
    }
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipe,{size_t(n/8),size_t(rows),1},{64,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
    },initializer_list<size_t>{});
    auto shape=ids.shape();
    shape.insert(shape.end(),{1,n});
    return A(shape,gbr::float16,plan,{gbr::contiguous(x),ids,packed,scales,biases,tokens});
}

inline A expert_matrix(const A& x,const A& tokens,const vector<A>& blocks,const A& packed,const A& scales,const A& biases,int bits){
    static thread_local map<int,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[bits];
    if(!pipe){
        Library lib("#define EXPERTS\n#define GROUP 64\n#define SPLIT 0\n#define BITS "+to_string(bits)+"\n"+prompt_source);
        pipe=lib.pipeline("prompt_gemm");
    }
    int rows=tokens.size(),n=packed.shape(1),k=x.shape(-1);
    int layout[]={rows,n,k,k,1};
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipe,{size_t(n/32),size_t(blocks[0].shape(0)),1},{128,1,1},
         {in(0),in(1),in(2),in(3),in(4),in(5),in(6),in(7),out(0)}}
    },initializer_list<size_t>{});
    return A({rows,1,n},gbr::float16,plan,
             {gbr::contiguous(x),packed,scales,biases,A(layout,{5},gbr::int32),blocks[0],blocks[1],tokens});
}
}
