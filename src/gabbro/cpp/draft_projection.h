#pragma once
#include "metal_projection.h"
#include "ane.h"

namespace native {
inline A draft_norm(const A& x,const A& weight,const vector<A>& previous={}){
    int width=x.shape(1),offset=0;
    vector<Dispatch> steps;
    vector<A> args{weight};
    auto append=[&](const A& part){
        auto dispatch=part.dtype()==gbr::float16?program::draft_norm:program::draft_norm_float;
        size_t i=args.size();
        args.push_back(part.dtype()==gbr::float16?part:fp32(part));
        args.emplace_back(initializer_list<int>{width,offset},gbr::int32);
        steps.push_back(dispatch(part.shape(0),width==2048?512:1024,in(i),in(i+1)));
        offset+=part.shape(0);
    };
    for(auto& part:previous) append(part);
    append(x);
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A({offset,width},gbr::float16,plan,args);
}

inline A draft_input(const Weights& w,const A& hidden,const A& embedding,DraftProjection* accelerator,
                     bool prompt,const vector<A>& previous={}){
    auto token=draft_norm(embedding,w.prepared.at("mtp.pre_fc_norm_embedding.weight"));
    auto state=draft_norm(hidden,w.prepared.at("mtp.pre_fc_norm_hidden.weight"),previous);
    if(state.shape(0)!=embedding.shape(0)) throw runtime_error("draft alignment");
    auto emb=accelerator?accelerator->run(token,accelerator->usage,prompt):w.linear(DraftProjection::name,token);
    auto projected=w.linear("mtp.fc_hidden",gbr::reshape(state,{-1,2048}));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::draft_add(state.shape(0))
    },initializer_list<size_t>{});
    return A(state.shape(),gbr::float16,plan,{projected,emb});
}
}
