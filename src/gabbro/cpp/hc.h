#pragma once
#include "weights.h"
#include "metal_plan.h"

namespace hc {
inline A grouped_norm(const A& x,const A& scale){
    int n=int(x.size()/8192);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        x.dtype()==gbr::float16?native::program::hc_group(n,native::in(0),native::in(1),native::out(0)):
            native::program::hc_group_float(n)
    },initializer_list<size_t>{});
    return A({n,4,2048},gbr::float16,plan,{x.dtype()==gbr::float16?x:fp32(x),scale});
}

inline A final_mix(const A& x,const A& up){
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_final(n)
    },initializer_list<size_t>{});
    return A({n,2048},gbr::float16,plan,{gbr::contiguous(x),gbr::contiguous(up)});
}

inline pair<A,A> combine(const A& x,const A& up,const A& inject){
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_mix(n)
    },initializer_list<size_t>{});
    auto result=A::make_arrays({{n,2048},{n,4,1}},{gbr::float16,gbr::float16},plan,
                               {gbr::contiguous(x),gbr::contiguous(up),inject});
    return {result[0],result[1]};
}

}

namespace native {
inline A chunk_residual(const A& h,const vector<A>& parts,const A& scale){
    vector<A> inputs{gbr::contiguous(h),scale};
    vector<Dispatch> steps;
    int start=0;
    for(const auto& part:parts){
        size_t index=inputs.size();
        inputs.push_back(part);
        inputs.emplace_back(start);
        steps.push_back(program::hc_chunk(part.shape(0),in(index),in(index+1)));
        start+=part.shape(0);
    }
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A(h.shape(),gbr::float16,plan,std::move(inputs));
}

inline A residual(const A& h,const A& branch,const A& scale){
    static thread_local array<shared_ptr<Plan>,4> plans;
    shared_ptr<Plan> prompt;
    auto& plan=h.shape(0)<=4?plans.at(h.shape(0)-1):prompt;
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        program::hc_residual(h.size()/8192)
    },initializer_list<size_t>{});
    return A(h.shape(),gbr::float16,plan,{h,branch,scale});
}
}
