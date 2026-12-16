#pragma once
#include "weights.h"
#include "metal_plan.h"

namespace native {
inline A normalized_embedding(const A& x){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void normalized_embedding(device const half* x,device float* y,uint t [[thread_index_in_threadgroup]]){
        threadgroup float partial[16];
        float4 v=float4(*(device const half4*)(x+4*t));
        float sum=0;
        for(uint i=0;i<4;i++) sum+=v[i]*v[i];
        sum=simd_sum(sum);
        if(t%32==0) partial[t/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(t<32){
            float total=simd_sum(t<16?partial[t]:0.f);
            if(!t) partial[0]=precise::rsqrt(total+1.e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(device float4*)(y+4*t)=v*partial[0];
    })msl").pipeline("normalized_embedding");
    static thread_local auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,1,1},{512,1,1},{in(0),out(0)}}
    },initializer_list<size_t>{});
    return A({2048},mx::float32,plan,{x});
}

inline A label_probabilities(const A& logits,const vector<int>& ids){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void label_probabilities(device const half* logits,device const uint* ids,
        device const uint& count,device float* out,uint t [[thread_index_in_threadgroup]]){
        float4 values=-INFINITY;
        for(uint j=0;j<4;j++) if(t*4+j<count) values[j]=float(logits[ids[t*4+j]]);
        float high=simd_max(max(max(values.x,values.y),max(values.z,values.w)));
        float4 weights=fast::exp(values-high);
        float sum=0;
        for(uint j=0;j<4;j++) sum+=weights[j];
        float scale=1.f/simd_sum(sum);
        for(uint j=0;j<4;j++) if(t*4+j<count) out[t*4+j]=weights[j]*scale;
    })msl").pipeline("label_probabilities");
    int n=int(ids.size());
    if(n<2 || n>26 || any_of(ids.begin(),ids.end(),[&](int i){return i<0 || size_t(i)>=logits.size();}))
        throw invalid_argument("Invalid readout labels");
    static thread_local auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,1,1},{32,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A({n},mx::float32,plan,{logits,A(ids.begin(),{n},mx::int32),A(n)});
}

template<int Streams=4>
inline A token_streams(const Weights& w,const A& ids){
    static_assert(Streams==4 || Streams==1);
    static auto kernel=Library("#define STREAMS "+to_string(Streams)+"\n"+R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void token_streams(device const int* ids,device const uchar* packed,
        device const half* scales,device const half* biases,device half* streams,
        uint2 pos [[thread_position_in_grid]]){
        uint i=uint(ids[pos.y])*2048+pos.x;
        half value=scales[i/64]*packed[i]+biases[i/64];
        for(uint stream=0;stream<STREAMS;stream++) streams[(STREAMS*pos.y+stream)*2048+pos.x]=value;
    })msl").pipeline("token_streams");
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=ids.shape(0);
    shared_ptr<Plan> prompt;
    auto& plan=n>4?prompt:plans.at(n-1);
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
    return A({n,2048*Streams},mx::float16,plan,{ids,packed,scale,bias});
}
inline A ple_rows(const Weights& w,const Weights::Packed& packed){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void expand_ple(device const uchar* data,device const bfloat* scales,
        device const bfloat* biases,device const half* multiplier,device half* y,
        uint i [[thread_position_in_grid]]){
        uint g=i/32;
        uchar code=(data[i/2]>>((i%2)*4))&15;
        bfloat value=scales[g]*code+biases[g];
        y[i]=half(value)*multiplier[0];
    })msl").pipeline("expand_ple");
    int n=int(packed.w.size()/256);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(n)*8,1,1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A({n,2048},mx::float16,plan,{
        A(packed.w.begin(),{n,256},mx::uint32),A(packed.s.begin(),{n,64},mx::uint16),
        A(packed.b.begin(),{n,64},mx::uint16),w.at(w.ple+"ngram_embedding.weight_scale")});
}
}
