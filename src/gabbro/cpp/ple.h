#pragma once
#include "rattle/decode.h"
#include "hc.h"
#include "metal_projection.h"

namespace native {
inline A ple_gate(const A& h,const A& keys,const A& values,const A& query_scale,const A& key_scale){
    static auto gate=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    inline half ple_activation(half dot,half divisor){
        half g=dot/divisor;
        g=sign(g)*precise::sqrt(max(abs(g),half(1e-6f)));
        auto s=1/(1+precise::exp(abs(g)));
        return g<0?s:1-s;
    }
    kernel void ple_gate(device const half* hidden,device const half* keys,
        device const half* values,device const float* query_scale,device const float* key_scale,
        device const half& divisor,device half* gated,uint tid [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]]){
    )msl"+string(rattle::ple_gate)+R"msl(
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
    )msl"+hc::grouped_body+R"msl(
    }
    inline half ple_silu(half z){
        auto s=1/(1+precise::exp(abs(z)));
        return half(z<0?s:1-s)*z;
    }
    kernel void ple_temporal(device const half* h,device const half* gated,device const half* x,
        device const half* previous,device const half* weights,device half* y,device half* window,
        uint2 gid [[thread_position_in_grid]],uint2 grid [[threads_per_grid]]){
    )msl"+string(rattle::ple_temporal)+R"msl(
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
