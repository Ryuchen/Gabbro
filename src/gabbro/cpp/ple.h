#pragma once
#include "metal_projection.h"

namespace native {
inline A ple_gate(const A& h,const A& keys,const A& values,const A& query_scale,const A& key_scale){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=h.shape(0);
    shared_ptr<Plan> prompt;
    auto& plan=n>4?prompt:plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        program::ple_gate(n)
    },initializer_list<size_t>{});
    // A literal divisor contracts to a rounded reciprocal before the FP16 division.
    static const A divisor=halfval(sqrtf(2048));
    return A(h.shape(),gbr::float16,plan,{h,keys,values,query_scale,key_scale,divisor});
}

inline vector<A> ple_convolution(const A& h,const A& gated,const A& scale,const A& prefix,const A& weight){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=h.shape(0);
    if(n>4){
        auto grouping=make_shared<Plan>(vector<Dispatch>{
            program::hc_group(n,in(0),in(1),out(0))
        },initializer_list<size_t>{});
        A normalized(h.shape(),gbr::float16,grouping,{gated,scale});
        auto convolution=make_shared<Plan>(vector<Dispatch>{
            program::ple_temporal(n,in(2))
        },initializer_list<size_t>{});
        return A::make_arrays({h.shape(),{9,8192}},{gbr::float16,gbr::float16},convolution,
            {h,gated,normalized,prefix,weight});
    }
    auto& plan=plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        program::hc_group(n,in(1),in(2),tmp(0)),
        program::ple_temporal(n,tmp(0))
    },initializer_list<size_t>{h.nbytes()});
    return A::make_arrays({h.shape(),{9+n,8192}},{gbr::float16,gbr::float16},plan,{h,gated,scale,prefix,weight});
}
}
