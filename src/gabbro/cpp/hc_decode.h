// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
// Modified for native MLX launch arguments and M1 Max decode windows.
#pragma once
#include "weights.h"
#include "metal_plan.h"

#include "affine_rows.h"
#include "top_token.h"

namespace native {
struct MixLayout {
    size_t down_rows,down_groups,down_threads,up_rows,up_groups,up_threads;
};
inline MixLayout mix_layout(unsigned rows,unsigned inject){
    auto mix_schedule=[](unsigned width,unsigned groups,unsigned threads,
                         unsigned outputs,unsigned up_groups,unsigned up_threads){
        return MixLayout{width,groups,threads,outputs,up_groups,up_threads};
    };
#include "rattle/mix_layout.inc"
}

inline string mix_program(int down,int up,int inject){
    const auto window=mix_layout(2,0);
    return rattle::msl::mix(down,up,inject?inject:down,inject!=0,rattle::msl::projection_math,
                            window.up_rows,window.up_threads,mix_layout(1,0).down_rows,
                            rattle::msl::hc_down,window.down_rows,rattle::msl::hc_up);
}

using MixPlans=array<shared_ptr<Plan>,rattle::model::verification_rows>;

inline void compile_mix(const Library& lib,bool inject,MixPlans& plans,MixPlans* scores,MixPlans* verification=nullptr){
    auto single=lib.pipeline(rattle::msl::entry::hc_down_single);
    auto down=lib.pipeline(rattle::msl::entry::hc_down),up=lib.pipeline(rattle::msl::entry::hc_up);
    bool head=scores!=nullptr;
    size_t candidates=0;
    NS::SharedPtr<MTL::ComputePipelineState> top;
    auto limit=plans.size();
    vector<Dispatch> steps;
    MixLayout layout{};
    auto down_projection=[&](unsigned n,bool scalar){
        steps.clear();
        layout=mix_layout(n,inject);
        steps.push_back(program::mix_down(scalar?single:down,inject,n,layout.down_groups,layout.down_threads));
    };
    auto up_projection=[&](unsigned n){
        steps.push_back(program::mix_up(up,inject,head,n,layout.up_groups,layout.up_threads));
    };
    auto project_tokens=[&](int n,bool reduce){
        using namespace rattle::model;
        auto [tile,columns,groups,rows]=affine_layout(hidden,vocabulary,head_bits,head_group,n);
        Library projection(rattle::msl::affine_rows(false,"",false,reduce,false,rattle::msl::projection_math,
                           hidden,vocabulary,head_group,head_bits,tile,columns,n)+(reduce?top_token_source:""));
        steps.push_back(program::affine_head(projection.pipeline(rattle::msl::entry::affine_rows),rows,groups,reduce));
        if(reduce){
            candidates=size_t(n)*vocabulary/columns*sizeof(uint32_t);
            top=projection.pipeline("top_token");
        }
    };
    auto save_scores=[&](unsigned slot,size_t hidden,size_t partial,size_t projection){
        scores->at(slot)=make_shared<Plan>(steps,initializer_list<size_t>{hidden,partial,projection});
        steps.pop_back();
    };
    auto save_head=[&](unsigned slot,size_t hidden,size_t partial,size_t projection,unsigned parts){
        auto rows=slot+1;
        auto sequence=steps;
        sequence.push_back(program::head_top(top,rows,parts));
        if(parts>1) sequence.push_back(program::verify_tokens(rows));
        vector<size_t> offsets;
        size_t pairs=parts>1?rows*parts*2*sizeof(uint32_t):0;
        auto bytes=Workspace::layout(0,SIZE_MAX,{hidden,partial,projection,candidates,pairs},
                                    [&](size_t start){offsets.push_back(start);});
        auto& dst=parts>1?*verification:plans;
        dst.at(slot)=make_shared<Plan>(std::move(sequence),std::move(offsets),bytes,true);
    };
    auto save_layer=[&](unsigned slot,size_t hidden,size_t partial){
        plans.at(slot)=make_shared<Plan>(std::move(steps),initializer_list<size_t>{hidden,partial});
    };
#include "rattle/mix_programs.inc"
}

inline pair<A,A> mix_layer(const Weights& w,const string& prefix,const A& h,bool inject=true){
    auto d=prefix+rattle::model::mix_parts[0],u=prefix+rattle::model::mix_parts[1],b=prefix+rattle::model::mix_parts[2];
    int n=h.shape(0);
    int db=w.formats.at(d).second,ub=w.formats.at(u).second,ib=inject?w.formats.at(b).second:0;
    static thread_local map<array<int,3>,MixPlans> layouts;
    auto& plans=layouts[{db,ub,ib}];
    if(!plans[0]){
        Library lib(mix_program(db,ub,ib));
        compile_mix(lib,inject,plans,nullptr);
    }
    vector<A> inputs{h,w.at(prefix+"hc_norm.weight")};
    w.bind_affine(inputs,{d,u});
    shared_ptr<Plan> plan;
    auto select_plan=[&](unsigned slot){plan=plans.at(slot);};
    auto bind_injection=[&]{w.bind_affine(inputs,{b});};
    auto mixed=[&](int width){return pair{A({n,width},gbr::float16,plan,inputs),halfval(0)};};
    auto injected=[&](int width,int groups,unsigned output,unsigned injection){
        auto result=A::make_arrays({{n,width},{n,groups,1}},{gbr::float16,gbr::float16},plan,inputs);
        return pair{result.at(output),result.at(injection)};
    };
#include "rattle/hc_result.inc"
}
}
