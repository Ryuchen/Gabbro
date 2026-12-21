#pragma once
#include "metal_projection.h"
#include "ane.h"

namespace native {
inline A draft_norm(const A& x,const A& weight,const vector<A>& previous={}){
    int width=x.shape(1);
    vector<Dispatch> steps;
    vector<A> args{weight};
    auto previous_count=previous.size();
    const A* part=nullptr;
    auto select_previous=[&](unsigned index){part=&previous[index];};
    auto select_current=[&]{part=&x;};
    auto is_half=[&]{return part->dtype()==gbr::float16;};
    auto append=[&](const A& value,int offset,size_t threads,auto dispatch){
        size_t i=args.size();
        args.push_back(value);
        args.emplace_back(initializer_list<int>{width,offset},gbr::int32);
        steps.push_back(dispatch(part->shape(0),threads,i));
        return part->shape(0);
    };
    auto append_half=[&](int offset,size_t threads){return append(*part,offset,threads,program::draft_norm);};
    auto append_float=[&](int offset,size_t threads){return append(fp32(*part),offset,threads,program::draft_norm_float);};
    auto length=[&]{
#include "rattle/draft_norm.inc"
    };
    int offset=length();
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A({offset,width},gbr::float16,plan,args);
}

inline A draft_input(const Weights& w,const A& hidden,const A& embedding,DraftProjection* accelerator,
                     bool prompt,const vector<A>& previous={}){
    bool accelerated=accelerator!=nullptr;
    auto normalized_token=[&]{return draft_norm(embedding,w.prepared.at(rattle::model::draft_norms[0]));};
    auto normalized_hidden=[&]{return draft_norm(hidden,w.prepared.at(rattle::model::draft_norms[1]),previous);};
    int rows=embedding.shape(0);
    auto state_rows=[](const A& state){return state.shape(0);};
    auto invalid_alignment=[]{throw runtime_error("draft alignment");};
    auto embedding_ane=[&](const A& token){return accelerator->run(token,accelerator->usage,prompt);};
    auto embedding_gpu=[&](const A& token){return w.linear(DraftProjection::name,token);};
    auto hidden_projection=[&](const A& state,int width){return w.linear(rattle::model::draft_hidden,gbr::reshape(state,{-1,width}));};
    auto add_projection=[](const A& state,const A& projected,const A& emb){
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::draft_add(state.shape(0))
        },initializer_list<size_t>{});
        return A(state.shape(),gbr::float16,plan,{projected,emb});
    };
#include "rattle/ane_projection_input.inc"
}
}
