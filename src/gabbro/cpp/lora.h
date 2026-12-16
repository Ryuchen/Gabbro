#pragma once
#include "metal_plan.h"
#include <bit>

namespace native {
inline const string lora_source=R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Dims {uint m,n,k,parts;};
kernel void lora_vector(device const half* x,device const Weight* a,device float* y,
                       constant Dims& d,uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[4][4];
    uint j=group*4+lane%4;
    float sum=0;
    for(uint i=warp*32+lane/4*4;i<d.k;i+=128)
        if(j<d.n) for(uint v=0;v<4;v++) sum=fma(float(x[i+v]),float(a[(i+v)*d.n+j]),sum);
    for(ushort step=16;step>=4;step/=2) sum+=simd_shuffle_down(sum,step);
    if(lane<4) partial[warp][lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp && lane<4 && j<d.n){
        for(uint i=1;i<4;i++) sum+=partial[i][lane];
        y[j]=float(Mid(sum));
    }
}
kernel void lora_expand(device const float* x,device const float* b,device const half* base,
                        device half* y,constant Dims& d,uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]){
    uint j=group*4+lane%4;
    float sum=0;
    for(uint i=lane/4*4;i<d.k;i+=32)
        if(j<d.n) for(uint v=0;v<4;v++) sum=fma(x[i+v],b[(i+v)*d.n+j],sum);
    for(ushort step=16;step>=4;step/=2) sum+=simd_shuffle_down(sum,step);
    if(lane<4 && j<d.n) y[j]=base[j]+half(sum);
}
template<typename X,typename W,bool expand>
inline void product(device const X* x,device const W* w,device float* mid,device const half* base,
                    device half* y,constant Dims& d,uint2 tile,uint lane){
    uint r=tile.y*8+(lane&16)/4+((lane>>1)&3);
    uint c=tile.x*8+((lane>>1)&4)+2*(lane&1);
    float2 total=0;
    uint span=d.k/d.parts;
    // The FP32 expansion reduces the trailing partial 16-wide tile first.
    uint tail=expand?span%16:0;
    uint padded=((tail+7)/8)*8;
    for(uint part=0;part<d.parts;part++){
        auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for(uint block=0;block<span;block+=8){
            uint i=part*span+(block<tail?span-tail+block:block-padded);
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
    int m=x.shape(0),k=x.shape(1),rank=a.shape(1),n=b.shape(1);
    string type=a.dtype()==mx::float16?"half":a.dtype()==mx::bfloat16?"bfloat":"float";
    static thread_local map<string,array<NS::SharedPtr<MTL::ComputePipelineState>,4>> kernels;
    auto& pipes=kernels[type];
    if(!pipes[0]){
        Library lib("#define Weight "+type+"\n#define Mid "+(type=="half"?"half":"float")+"\n"+lora_source);
        pipes={lib.pipeline("lora_vector"),lib.pipeline("lora_expand"),lib.pipeline("lora_down"),lib.pipeline("lora_up")};
    }
    // Preserve the split-K reduction order of the low-rank projection.
    int tiles=((m+31)/32)*((rank+31)/32);
    int parts=m>k?1:clamp(int(bit_ceil(unsigned(k/16/tiles))),2,32);
    size_t rows=(m+7)/8,step=m==1?4:8;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipes[m==1?0:2],{(rank+step-1)/step,rows,1},{m==1?128u:32u,1,1},{in(0),in(1),tmp(0),in(4)}},
        {pipes[m==1?1:3],{(n+step-1)/step,rows,1},{32,1,1},{tmp(0),in(2),in(3),out(0),in(5)}}
    },vector<size_t>{0},2048*128*sizeof(float));
    return A(base.shape(),mx::float16,plan,{x,a,b,base,A({m,rank,k,parts}),A({m,n,rank,1})});
}
}
