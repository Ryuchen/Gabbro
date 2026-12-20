#pragma once
#include "rattle/decode.h"
#include "metal_projection.h"
#include "ane.h"

namespace native {
template<bool Wide>
inline auto draft_norm_pipeline(){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void draft_norm(device const )msl"+string(Wide?"float":"half")+R"msl(* x,device const float* scale,
        device const uint2& layout,device half* y,uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],uint count [[threads_per_threadgroup]]){
        uint width=layout.x,threads=count,scale_base=0,output_row=layout.y+row;
        device half* out=y;
    )msl"+string(rattle::rms_rows)+R"msl(
    })msl").pipeline("draft_norm");
    return kernel;
}

inline A draft_norm(const A& x,const A& weight,const vector<A>& previous={}){
    int width=x.shape(1),offset=0;
    vector<Dispatch> steps;
    vector<A> args{weight};
    auto append=[&](const A& part){
        auto kernel=part.dtype()==gbr::float16?draft_norm_pipeline<false>():draft_norm_pipeline<true>();
        size_t i=args.size();
        args.push_back(part.dtype()==gbr::float16?part:fp32(part));
        args.emplace_back(initializer_list<int>{width,offset},gbr::int32);
        steps.push_back({kernel,{size_t(part.shape(0)),1,1},{width==2048?512u:1024u,1,1},
                         {in(i),in(0),in(i+1),out(0)}});
        offset+=part.shape(0);
    };
    for(auto& part:previous) append(part);
    append(x);
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A({offset,width},gbr::float16,plan,args);
}

inline A draft_input(const Weights& w,const A& hidden,const A& embedding,DraftProjection* accelerator,
                     bool prompt,const vector<A>& previous={}){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void draft_add(device const half* projected,device const half* embedding,
        device half* h,uint i [[thread_position_in_grid]]){
    )msl"+string(rattle::draft_add)+R"msl(
    })msl").pipeline("draft_add");
    auto token=draft_norm(embedding,w.prepared.at("mtp.pre_fc_norm_embedding.weight"));
    auto state=draft_norm(hidden,w.prepared.at("mtp.pre_fc_norm_hidden.weight"),previous);
    if(state.shape(0)!=embedding.shape(0)) throw runtime_error("draft alignment");
    auto emb=accelerator?accelerator->run(token,accelerator->usage,prompt):w.linear(DraftProjection::name,token);
    auto projected=w.linear("mtp.fc_hidden",gbr::reshape(state,{-1,2048}));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{state.size()/256,1,1},{256,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(state.shape(),gbr::float16,plan,{projected,emb});
}
}
