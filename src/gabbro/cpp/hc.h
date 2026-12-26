#pragma once
#include "weights.h"
#include "metal_plan.h"

namespace hc {
inline A grouped_norm(const A& x,const A& scale){
    bool half=x.dtype()==gbr::float16;
    auto elements=[&]{return x.size();};
    vector<native::Dispatch> steps;
    vector<A> inputs;
    auto bind_half=[&](int n){
        steps.push_back(native::program::hc_group(n,false));
        inputs.push_back(x);
    };
    auto bind_float=[&](int n){
        steps.push_back(native::program::hc_group_float(n));
        inputs.push_back(fp32(x));
    };
    auto result=[&](int n,int groups,int width){
        auto plan=make_shared<native::Plan>(std::move(steps),initializer_list<size_t>{});
        inputs.push_back(scale);
        return A({n,groups,width},gbr::float16,plan,std::move(inputs));
    };
#include "rattle/hc_grouping.inc"
}

inline A final_mix(const A& x,const A& up){
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_final(n)
    },initializer_list<size_t>{});
    return A({n,rattle::model::hidden},gbr::float16,plan,{gbr::contiguous(x),gbr::contiguous(up)});
}

inline pair<A,A> combine(const A& x,const A& up,const A& inject){
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_mix(n)
    },initializer_list<size_t>{});
    auto result=A::make_arrays({{n,rattle::model::hidden},{n,rattle::model::streams,1}},{gbr::float16,gbr::float16},plan,
                               {gbr::contiguous(x),gbr::contiguous(up),inject});
    return {result[0],result[1]};
}

}

namespace native {
inline A chunk_residual(const A& h,const vector<A>& parts,const A& scale){
    vector<A> inputs{gbr::contiguous(h),scale};
    vector<Dispatch> steps;
    auto count=parts.size();
    auto write_chunk=[&](unsigned i,int start){
        const auto& part=parts[i];
        size_t index=inputs.size();
        inputs.push_back(part);
        inputs.emplace_back(start);
        steps.push_back(program::hc_chunk(part.shape(0),index));
        return part.shape(0);
    };
#include "rattle/chunk_residual.inc"
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A(h.shape(),gbr::float16,plan,std::move(inputs));
}

inline A residual(const A& h,const A& branch,const A& scale){
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows> plans;
    auto plan=row_program(plans,h.shape(0),[&]{return program::hc_residual(h.size());});
    return A(h.shape(),gbr::float16,plan,{h,branch,scale});
}
}
