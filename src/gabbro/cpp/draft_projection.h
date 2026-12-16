#pragma once
#include "metal_projection.h"
#include "ane.h"

namespace native {
template<bool Wide>
inline auto draft_norm_pipeline(){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void draft_norm(device const )msl"+string(Wide?"float":"half")+R"msl(* x,device const float* scale,
        device const uint& width,device half* y,uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],uint count [[threads_per_threadgroup]]){
        threadgroup float partial[32];
        float sum=0;
        for(uint k=lane*4;k<width;k+=count*4)
            for(uint j=0;j<4;j++){
                float value=x[row*width+k+j];
                sum+=value*value;
            }
        sum=simd_sum(sum);
        if(lane%32==0) partial[lane/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<32){
            float total=simd_sum(lane<count/32?partial[lane]:0.f);
            if(!lane) partial[0]=precise::rsqrt(total/float(width)+1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane;i<width;i+=count)
            y[row*width+i]=half(float(x[row*width+i])*partial[0]*scale[i]);
    })msl").pipeline("draft_norm");
    return kernel;
}

inline A draft_norm(const A& x,const A& weight){
    int width=x.shape(1);
    auto kernel=x.dtype()==mx::float16?draft_norm_pipeline<false>():draft_norm_pipeline<true>();
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(0)),1,1},{width==2048?512u:1024u,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),mx::float16,plan,{mx::contiguous(x.dtype()==mx::float16?x:fp32(x)),weight,A(width)});
}

inline A draft_input(const Weights& w,const A& hidden,const A& embedding,DraftProjection* accelerator,bool prompt){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void draft_add(device const half* projected,device const half* embedding,
        device half* h,uint i [[thread_position_in_grid]]){
        h[i]=projected[i]+embedding[i/8192*2048+i%2048];
    })msl").pipeline("draft_add");
    auto token=draft_norm(embedding,w.prepared.at("mtp.pre_fc_norm_embedding.weight"));
    auto state=draft_norm(hidden,w.prepared.at("mtp.pre_fc_norm_hidden.weight"));
    auto emb=accelerator?accelerator->run(token,accelerator->usage,prompt):w.linear(DraftProjection::name,token);
    auto projected=w.linear("mtp.fc_hidden",mx::reshape(state,{-1,2048}));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{hidden.size()/256,1,1},{256,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(hidden.shape(),mx::float16,plan,{projected,emb});
}
}
