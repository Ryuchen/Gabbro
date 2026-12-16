#pragma once
#include "hc.h"
#include "metal_projection.h"

namespace native {
// Draft HC rounds the projected activations and each stream contribution
// to FP16. Target HC retains FP32 partials, so the two cannot share its epilogue.
inline pair<A,A> draft_mix(const Weights& w,const string& p,const A& h,bool inject){
    static Library lib("#include <metal_stdlib>\nusing namespace metal;\n"+hc::math+R"msl(
    kernel void draft_group(device const half* x,device const float* scale,device half* out,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
        constexpr uint STEP=4,N=512;
    )msl"+hc::grouped_body+R"msl(
    }
    kernel void draft_activate(device const half* down,device half* activated,
        uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::activate_body+R"msl(
    }
    kernel void draft_mix(device const half* x,device const half* up,device const half* injection,
        device half* mixed,device half* scale,uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::combine_body+"}");
    static auto group=lib.pipeline("draft_group"),act=lib.pipeline("draft_activate"),mix=lib.pipeline("draft_mix");
    int n=h.shape(0);
    size_t rows=n;
    auto norm=make_shared<Plan>(vector<Dispatch>{
        {group,{1,4*rows,1},{512,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    auto x=A(h.shape(),mx::float16,norm,{h,w.prepared.at(p+"hc_norm.weight")});
    auto down=project(w,p+"input_mix_weight_down",x);
    auto activation=make_shared<Plan>(vector<Dispatch>{
        {act,{rows,1,1},{256,1,1},{in(0),out(0)}}
    },initializer_list<size_t>{});
    auto up=project(w,p+"input_mix_weight_up",A({n,256},mx::float16,activation,{down}));
    auto combine=make_shared<Plan>(vector<Dispatch>{
        {mix,{8,rows,1},{256,1,1},{in(0),in(1),in(2),out(0),out(1)}}
    },initializer_list<size_t>{});
    // The final mixer only consumes the first output.
    auto injection=inject?project(w,p+"block_inject_weight",x):down;
    auto out=A::make_arrays({{n,2048},{n,4,1}},{mx::float16,mx::float16},combine,{x,up,injection});
    return {out[0],out[1]};
}
}
