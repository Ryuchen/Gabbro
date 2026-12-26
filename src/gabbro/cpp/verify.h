#pragma once
#include "rattle/decode.h"
#include "select_eight.h"
#include "weights.h"
#include "metal_plan.h"

// Adapted from oMLX qwen35_moe_routed_decode and the local D30 vec/prevec kernels.
// Keep the two contributions to each split 3-bit field in the original order.
namespace verify {
// Adapted from oMLX qwen35_moe_router.py. Match MLX's two 128-value
// reductions before ranking the rounded FP16 probabilities by value and ID.
inline pair<A,A> route(const A& logits){
    int n=logits.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::select_eight(n)
    },initializer_list<size_t>{});
    constexpr int selected=rattle::model::experts_per_token;
    auto result=A::make_arrays({{n,selected},{n,selected}},{gbr::uint32,gbr::float16},plan,{gbr::contiguous(logits)});
    return {result[0],result[1]};
}

inline const string header=native::expert_sigmoid+rattle::msl::swiglu_store+native::expert_dot;
inline vector<A> expert_inputs(const Weights& weights,const string& p,const A& x){
    vector<A> args{x};
    enum {shared_down,shared_gate,shared_up,shared_scale,routed_down,routed_pair};
    constexpr auto& names=rattle::model::expert_names;
    auto bind_weight=[&](unsigned i){args.push_back(weights.at(p+names[i]+".weight"));};
    auto bind_scales=[&](unsigned i){args.push_back(weights.at(p+names[i]+".scales"));};
    auto bind_biases=[&](unsigned i){args.push_back(weights.at(p+names[i]+".biases"));};
#include "rattle/expert_bind.inc"
    return args;
}
}

namespace native {
inline A router(const A& x,const A& weight){
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows> plans;
    int n=x.shape(0);
    auto plan=row_program(plans,n,[&]{return program::router_gemv(n);});
    return A({n,rattle::model::experts},gbr::float16,plan,{x,weight});
}


// M1 Max multirow routing folds contiguous K partitions in FP32.
// The single-row GEMV uses a different reduction tree.
inline A prompt_router(const A& x,const A& weight){
    int n=x.shape(0);
    unsigned rows=n;
    auto route_one=[&]{return router(x,weight);};
    auto route_tiles=[&](int parts,int bits,int group){return tiled_gemm(x,weight,parts,bits,group);};
    auto route_prompt=[&](size_t gx,size_t gy,size_t threads,int experts){
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::prompt_router(gy,gx,threads)
        },initializer_list<size_t>{});
        return A({n,experts},gbr::float16,plan,{gbr::contiguous(x),weight,A(n)});
    };
#include "rattle/router_layout.inc"
}

inline A experts(const Weights& w,const string& prefix,const A& x,const A& logits,
                 const optional<pair<A,A>>& residual=nullopt){
    int n=x.shape(0);
    int bits=w.formats.at(prefix+rattle::model::packed_experts).second;
    static thread_local array<array<shared_ptr<Plan>,rattle::model::verification_rows>,2> plans[2];
    auto layout=[&](unsigned rows,bool residual){
        shared_ptr<Plan>* slot=nullptr;
        auto has_plan=[&](bool inject,unsigned precision,unsigned row){
            slot=&plans[inject].at(precision).at(row);
            return bool(*slot);
        };
        auto cached_plan=[&]{return *slot;};
        auto save_plan=[&](const shared_ptr<Plan>& value){*slot=value;};
        optional<Library> lib;
        vector<Dispatch> steps;
        auto prepare_kernels=[&](bool inject){
            lib.emplace(rattle::msl::experts(verify::header,inject,bits,n,select_eight_source));
        };
        auto select_routes=[&](unsigned count){steps.push_back(program::expert_select(lib->pipeline("select_eight"),count));};
        auto evaluate_gate=[&](unsigned groups){
            steps.push_back(program::expert_gate(lib->pipeline(rattle::msl::entry::expert_gate),groups));
        };
        auto evaluate_down=[&](bool inject,unsigned groups){
            steps.push_back(program::expert_down(lib->pipeline(rattle::msl::entry::expert_down),inject,groups));
        };
        auto expert_plan=[&](size_t ids,size_t scores,size_t hidden){
            return make_shared<Plan>(std::move(steps),initializer_list<size_t>{ids,scores,hidden});
        };
#include "rattle/expert_dispatch.inc"
    };
    auto plan=layout(n,bool(residual));
    auto inputs=verify::expert_inputs(w,prefix,x);
    auto output_width=[&]{
        bool inject=residual.has_value();
        auto bind_logits=[&]{inputs.push_back(logits);};
        auto bind_residual=[&]{inputs.push_back(residual->first);};
        auto bind_scale=[&]{inputs.push_back(residual->second);};
#include "rattle/expert_output.inc"
    };
    int width=output_width();
    return A({n,width},gbr::float16,plan,std::move(inputs));
}
}
