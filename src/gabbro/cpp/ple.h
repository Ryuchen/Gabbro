#pragma once
#include "metal_projection.h"

namespace native {
inline A ple_gate(const A& h,const A& keys,const A& values,const A& query_scale,const A& key_scale){
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows> plans;
    int n=h.shape(0);
    auto plan=row_program(plans,n,[&]{return program::ple_gate(n);});
    // A literal divisor contracts to a rounded reciprocal before the FP16 division.
    static const auto value=bit_cast<gbr::float16_t>(uint16_t(rattle::rattle_ple_divisor(rattle::model::hidden)));
    static const A divisor(&value,{},gbr::float16);
    return A(h.shape(),gbr::float16,plan,{h,keys,values,query_scale,key_scale,divisor});
}

inline vector<A> ple_convolution(const A& h,const A& gated,const A& scale,const A& prefix,const A& weight,bool verify){
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows> plans;
    int n=h.shape(0);
    vector<Dispatch> steps;
    optional<A> normalized;
    auto cached=[&](unsigned i){return bool(plans.at(i));};
    auto normalize=[&](bool fused){steps.push_back(program::hc_group(n,fused));};
    auto materialize_norm=[&]{
        auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
        steps.clear();
        normalized.emplace(h.shape(),gbr::float16,plan,vector<A>{gated,scale});
    };
    auto temporal=[&](bool fused){steps.push_back(program::ple_temporal(n,fused));};
    auto save_window=[&](unsigned i){
        plans.at(i)=make_shared<Plan>(std::move(steps),initializer_list<size_t>{h.nbytes()});
    };
    auto prompt_window=[&](int height,int width){
        auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
        return A::make_arrays({h.shape(),{height,width}},{gbr::float16,gbr::float16},plan,
            {h,gated,*normalized,prefix,weight,A(n)});
    };
    auto decode_window_result=[&](unsigned slot,int height,int width){
        return A::make_arrays({h.shape(),{height,width}},{gbr::float16,gbr::float16},plans.at(slot),
            {h,gated,scale,prefix,weight,A(0)});
    };
#include "rattle/ple_temporal_layout.inc"
}
}
