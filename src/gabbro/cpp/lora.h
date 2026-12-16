#pragma once
#include "prompt_gemm.h"
#include <bit>

namespace native {
inline const string lora_source=column_source+R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Dims {uint m,n,k,parts;};
kernel void lora_column(device const half* x,device const Weight* a,device float* y,
                        constant Dims& d,uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[16];
    float sum=column_dot(x+row*d.k,a,d.k,d.m,lane,warp,partial);
    if(!warp && !lane) y[row]=float(Mid(sum));
}
kernel void lora_scalar(device const float* x,device const float* b,device const half* base,
                        device half* y,constant Dims& d,uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[16];
    float sum=column_dot(x+row*d.k,b,d.k,d.m,lane,warp,partial);
    if(!warp && !lane) y[row]=base[row]+half(sum);
}
template<typename T,typename W>
inline float vector_dot(device const T* x,device const W* w,constant Dims& d,
                        uint group,uint lane,uint warp,threadgroup float* partial){
    uint j=group*4+lane%4;
    uint groups=d.k>=256 && d.n>=4 && d.n<1024?4:1;
    float sum=0;
    for(uint i=warp*32+lane/4*4;i<d.k;i+=32*groups)
        if(j<d.n) for(uint v=0;v<4 && i+v<d.k;v++)
            sum=fma(float(x[i+v]),float(w[(i+v)*d.n+j]),sum);
    for(ushort step=16;step>=4;step/=2) sum+=simd_shuffle_down(sum,step);
    if(groups==1) return sum;
    if(lane<4) partial[warp*4+lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp && lane<4) for(uint i=1;i<4;i++) sum+=partial[i*4+lane];
    return sum;
}
kernel void lora_vector(device const half* x,device const Weight* a,device float* y,
                       constant Dims& d,uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[16];
    float sum=vector_dot(x,a,d,group,lane,warp,partial);
    uint j=group*4+lane;
    if(!warp && lane<4 && j<d.n) y[j]=float(Mid(sum));
}
kernel void lora_expand(device const float* x,device const float* b,device const half* base,
                        device half* y,constant Dims& d,uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[16];
    float sum=vector_dot(x,b,d,group,lane,warp,partial);
    uint j=group*4+lane;
    if(!warp && lane<4 && j<d.n) y[j]=base[j]+half(sum);
}
template<typename X,typename W,bool expand>
inline void product(device const X* x,device const W* w,device float* mid,device const half* base,
                    device half* y,constant Dims& d,uint2 tile,uint lane){
    uint r=tile.y*8+(lane&16)/4+((lane>>1)&3);
    uint c=tile.x*8+((lane>>1)&4)+2*(lane&1);
    float2 total=0;
    uint span=d.k/d.parts/16*16;
    // The FP32 expansion reduces the trailing partial 16-wide tile first.
    uint tail=d.parts==1?d.k%16:0;
    uint padded=((tail+7)/8)*8;
    for(uint part=0;part<d.parts;part++){
        auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        uint length=part+1==d.parts?d.k-part*span:span;
        for(uint block=0;block<length;block+=8){
            uint i=part*span+(block<tail?length-tail+block:block-padded);
            simdgroup_float8x8 lhs,rhs;
            for(uint j=0;j<2;j++){
                uint k=i+c%8+j,l=i+r%8;
                lhs.thread_elements()[j]=r<d.m && k<d.k?float(x[r*d.k+k]):0.f;
                rhs.thread_elements()[j]=c+j<d.n && l<d.k?float(w[l*d.n+c+j]):0.f;
            }
            simdgroup_multiply_accumulate(acc,lhs,rhs,acc);
        }
        for(uint j=0;j<2;j++) total[j]+=acc.thread_elements()[j];
    }
    if(r<d.m) for(uint j=0;j<2;j++) if(c+j<d.n){
        uint pos=r*d.n+c+j;
        if(expand) y[pos]=base[pos]+half(total[j]);
        else mid[pos]=float(Mid(total[j]));
    }
}
kernel void lora_down(device const half* x,device const Weight* a,device float* mid,
                      constant Dims& d,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    product<half,Weight,false>(x,a,mid,nullptr,nullptr,d,tile,lane);
}
kernel void lora_up(device const float* x,device const float* b,device const half* base,device half* y,
                    constant Dims& d,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    product<float,float,true>(x,b,nullptr,base,y,d,tile,lane);
}
)msl";

inline A lora(const A& x,const A& a,const A& b,const A& base){
    int k=x.shape(-1),m=x.size()/k,rank=a.shape(1),n=b.shape(1);
    if(x.dtype()!=gbr::float16 || base.dtype()!=gbr::float16 || b.dtype()!=gbr::float32 ||
       (a.dtype()!=gbr::float16 && a.dtype()!=gbr::bfloat16 && a.dtype()!=gbr::float32))
        throw invalid_argument("Unexpected LoRA projection type");
    string type=a.dtype()==gbr::float16?"half":a.dtype()==gbr::bfloat16?"bfloat":"float";
    static thread_local map<string,array<NS::SharedPtr<MTL::ComputePipelineState>,6>> kernels;
    auto& pipes=kernels[type];
    if(!pipes[0]){
        Library lib("#define Weight "+type+"\n#define Mid "+(type=="half"?"half":"float")+"\n"+lora_source);
        pipes={lib.pipeline("lora_vector"),lib.pipeline("lora_expand"),lib.pipeline("lora_down"),lib.pipeline("lora_up"),
               lib.pipeline("lora_column"),lib.pipeline("lora_scalar")};
    }
    auto project=[&](int k,int n,int stage,vector<Binding> args)->Dispatch{
        if(n==1) return {pipes[4+stage],{size_t(m),1,1},{m==1?512u:k>64 && k>=16*m?256u:32u,1,1},args};
        if(m==1) return {pipes[stage],{size_t(n+3)/4,1,1},{k>=256 && n>=4 && n<1024?128u:32u,1,1},args};
        return {pipes[2+stage],{size_t(n+7)/8,size_t(m+7)/8,1},{32,1,1},args};
    };
    auto plan=make_shared<Plan>(vector<Dispatch>{
        project(k,rank,0,{in(0),in(1),tmp(0),in(4)}),
        project(rank,n,1,{tmp(0),in(2),in(3),out(0),in(5)})
    },vector<size_t>{0},bit_ceil(max(size_t(2048*128),size_t(m)*rank))*sizeof(float));
    return A(base.shape(),gbr::float16,plan,{x,a,b,base,A({m,rank,k,dense_parts(m,rank,k)}),A({m,n,rank,dense_parts(m,n,rank)})});
}
}
