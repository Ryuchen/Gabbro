#pragma once
#include "metal_plan.h"

namespace native {
// Follow the eight-row triangular solve and FP32 reduction order of MLX
// gated_delta_update.h. Each SIMD group owns eight value channels.
inline vector<A> prompt_delta(const A& q,const A& k,const A& v,const A& decay,const A& beta,const A& state){
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        program::prompt_delta()
    },initializer_list<size_t>{});
    return A::make_arrays({v.shape(),state.shape()},{gbr::float16,gbr::float32},plan,
                          {q,k,v,decay,beta,state,A(q.shape(1))});
}
}
