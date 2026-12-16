#pragma once
#include "hc.h"
#include "metal_projection.h"

namespace native {
inline A ple_gate(const A& h,const A& keys,const A& values,const A& query_scale,const A& key_scale){
    static auto gate=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void ple_gate(device const half* hidden,device const half* keys,
        device const half* values,device const float* query_scale,device const float* key_scale,
        device const half& divisor,device half* gated,uint tid [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]]){
        uint column=group.x*2048+tid*4;
        uint base=group.y*8192+column;
        float2 ss=0;
        for(uint i=0;i<4;i++){
            float2 x=float2(hidden[base+i],keys[base+i]);
            ss+=x*x;
        }
        threadgroup float2 squares[16];
        threadgroup half sums[16];
        ss=simd_sum(ss);
        if(tid%32==0) squares[tid/32]=ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<32){
            float2 total=simd_sum(tid<16?squares[tid]:float2(0));
            if(!tid) squares[0]=precise::rsqrt(total/2048.f+1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 inv=squares[0];
        half partial=0;
        for(uint i=0;i<4;i++){
            half q=half(float(hidden[base+i])*inv.x*query_scale[column+i]);
            half k=half(float(keys[base+i])*inv.y*key_scale[column+i]);
            half product=half(float(q)*float(k));
            partial=half(float(partial)+float(product));
        }
        partial=simd_sum(partial);
        if(tid%32==0) sums[tid/32]=partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<32){
            half dot=simd_sum(tid<16?sums[tid]:half(0));
            if(!tid){
                half g=dot/divisor;
                g=sign(g)*precise::sqrt(max(abs(g),half(1e-6f)));
                auto s=1/(1+precise::exp(abs(g)));
                sums[0]=g<0?s:1-s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=0;i<4;i++) gated[base+i]=sums[0]*values[group.y*2048+tid*4+i];
    })msl").pipeline("ple_gate");
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=h.shape(0);
    auto& plan=plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {gate,{4,size_t(n),1},{512,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
    },initializer_list<size_t>{});
    // A literal divisor contracts to a rounded reciprocal before the FP16 division.
    static const A divisor=halfval(sqrtf(2048));
    return A(h.shape(),mx::float16,plan,{h,keys,values,query_scale,key_scale,divisor});
}
}
