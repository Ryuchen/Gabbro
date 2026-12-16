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
    shared_ptr<Plan> prompt;
    auto& plan=n>4?prompt:plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {gate,{4,size_t(n),1},{512,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
    },initializer_list<size_t>{});
    // A literal divisor contracts to a rounded reciprocal before the FP16 division.
    static const A divisor=halfval(sqrtf(2048));
    return A(h.shape(),gbr::float16,plan,{h,keys,values,query_scale,key_scale,divisor});
}

inline vector<A> ple_convolution(const A& h,const A& gated,const A& scale,const A& prefix,const A& weight){
    static Library lib(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void ple_norm(device const half* x,device const float* scale,device half* out,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
        constexpr uint STEP=4,N=512;
    )msl"+hc::grouped_body+R"msl(
    }
    kernel void ple_temporal(device const half* h,device const half* gated,device const half* x,
        device const half* previous,device const half* weights,device half* y,device half* window,
        uint2 gid [[thread_position_in_grid]],uint2 grid [[threads_per_grid]]){
        uint row=gid.y,c=gid.x,i=row*8192+c;
        // Only verification can roll back. A prompt retains just the final nine rows.
        uint first=grid.y>4?grid.y:0;
        if(!row) for(uint t=first;t<9;t++) window[(t-first)*8192+c]=previous[t*8192+c];
        if(row+9>=first) window[(row+9-first)*8192+c]=x[i];
        float sum=0;
        for(uint j=0;j<4;j++){
            uint t=row+j*3;
            half v=t<9?previous[t*8192+c]:x[(t-9)*8192+c];
            sum+=float(v)*float(weights[c*4+j]);
        }
        half z=half(sum);
        auto s=1/(1+precise::exp(abs(z)));
        half delta=half(z<0?s:1-s)*z;
        half update=gated[i]+delta;
        y[i]=h[i]+update;
    })msl");
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=h.shape(0);
    static auto norm=lib.pipeline("ple_norm"),temporal=lib.pipeline("ple_temporal");
    if(n>4){
        auto grouping=make_shared<Plan>(vector<Dispatch>{
            {norm,{1,size_t(n)*4,1},{512,1,1},{in(0),in(1),out(0)}}
        },initializer_list<size_t>{});
        A normalized(h.shape(),gbr::float16,grouping,{gated,scale});
        auto convolution=make_shared<Plan>(vector<Dispatch>{
            {temporal,{32,size_t(n),1},{256,1,1},{in(0),in(1),in(2),in(3),in(4),out(0),out(1)}}
        },initializer_list<size_t>{});
        return A::make_arrays({h.shape(),{9,8192}},{gbr::float16,gbr::float16},convolution,
            {h,gated,normalized,prefix,weight});
    }
    auto& plan=plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {norm,{1,size_t(n)*4,1},{512,1,1},{in(1),in(2),tmp(0)}},
        {temporal,{32,size_t(n),1},{256,1,1},{in(0),in(1),tmp(0),in(3),in(4),out(0),out(1)}}
    },initializer_list<size_t>{h.nbytes()});
    return A::make_arrays({h.shape(),{9+n,8192}},{gbr::float16,gbr::float16},plan,{h,gated,scale,prefix,weight});
}
}
