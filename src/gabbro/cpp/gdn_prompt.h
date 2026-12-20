#pragma once
#include "metal_plan.h"
#include "prompt_delta.h"

namespace native {
// Follow the eight-row triangular solve and FP32 reduction order of MLX
// gated_delta_update.h. Each SIMD group owns eight value channels.
inline vector<A> prompt_delta(const A& q,const A& k,const A& v,const A& decay,const A& beta,const A& state){
    static auto kernel=Library(prompt_delta_source).pipeline("prompt_delta");
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,4,32},{32,4,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),out(0),out(1)}}
    },initializer_list<size_t>{});
    return A::make_arrays({v.shape(),state.shape()},{gbr::float16,gbr::float32},plan,
                          {q,k,v,decay,beta,state,A(q.shape(1))});
}
}
