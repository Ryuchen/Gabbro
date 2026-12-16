#pragma once
#include "weights.h"
#include "metal_plan.h"

namespace native {
inline A token_streams(const Weights& w,const A& ids){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void token_streams(device const int* ids,device const uchar* packed,
        device const half* scales,device const half* biases,device half* streams,
        uint2 pos [[thread_position_in_grid]]){
        uint i=uint(ids[pos.y])*2048+pos.x;
        half value=scales[i/64]*packed[i]+biases[i/64];
        for(uint stream=0;stream<4;stream++) streams[(4*pos.y+stream)*2048+pos.x]=value;
    })msl").pipeline("token_streams");
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=ids.shape(0);
    auto& plan=plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{8,size_t(n),1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    auto p=w.root+"embed_tokens";
    auto& packed=w.at(p+".weight");
    auto& scale=w.at(p+".scales");
    auto& bias=w.at(p+".biases");
    if(packed.shape()!=mx::Shape{248320,512} || packed.dtype()!=mx::uint32 ||
       scale.shape()!=mx::Shape{248320,32} || bias.shape()!=scale.shape() ||
       scale.dtype()!=mx::float16 || bias.dtype()!=mx::float16)
        throw invalid_argument("Unexpected token embedding layout");
    return A({n,8192},mx::float16,plan,{ids,packed,scale,bias});
}
}
