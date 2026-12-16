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
    return A({2048},gbr::float32,plan,{x});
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
    return A({n},gbr::float32,plan,{logits,A(ids.begin(),{n},gbr::int32),A(n)});
}

template<int Streams>
inline A embedding_rows(const A& ids,const A& weight,int group=0,int bits=0,
                        const A* scales=nullptr,const A* biases=nullptr){
    static_assert(Streams==4 || Streams==1);
    if(bits && (!scales || !biases)) throw invalid_argument("Missing affine embedding parameters");
    auto dtype=bits?scales->dtype():weight.dtype();
    if(ids.ndim()!=1 || ids.dtype()!=gbr::int32 || weight.ndim()!=2 ||
       (dtype!=gbr::float16 && dtype!=gbr::float32))
        throw invalid_argument("Unexpected embedding type");
    if(bits){
        if((group!=32 && group!=64 && group!=128) || bits<2 || bits>8 || bits==7 ||
           weight.dtype()!=gbr::uint32 || weight.shape(1)!=64*bits ||
           scales->shape()!=gbr::Shape{weight.shape(0),2048/group} ||
           biases->shape()!=scales->shape() || biases->dtype()!=dtype)
            throw invalid_argument("Unexpected affine embedding layout");
    }else if(weight.shape(1)!=2048) throw invalid_argument("Unexpected dense embedding layout");
    struct Program {
        NS::SharedPtr<MTL::ComputePipelineState> kernel;
        array<shared_ptr<Plan>,4> plans;
    };
    static thread_local map<array<int,3>,Program> cache;
    auto& program=cache[{bits,group,int(dtype.size())}];
    if(!program.kernel){
        auto source="#define STREAMS "+to_string(Streams)+"\n#define BITS "+to_string(bits)+
                    "\n#define GROUP "+to_string(group)+"\n#define Value "+(dtype==gbr::float16?"half":"float");
        program.kernel=Library(source+R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void token_streams(device const int* ids,
        #if BITS
            device const uchar* packed,device const Value* scales,device const Value* biases,
        #else
            device const Value* dense,
        #endif
            device Value* streams,uint2 pos [[thread_position_in_grid]]){
            uint i=uint(ids[pos.y])*2048+pos.x;
        #if BITS
            uint byte=i/8*BITS+(i%8)*BITS/8,shift=(i*BITS)%8;
            uint word=packed[byte];
            if(shift+BITS>8) word|=uint(packed[byte+1])<<8;
            uint code=(word>>shift)&((1u<<BITS)-1);
            Value value=fma(scales[i/GROUP],Value(code),biases[i/GROUP]);
        #else
            Value value=dense[i];
        #endif
            for(uint s=0;s<STREAMS;s++) streams[(STREAMS*pos.y+s)*2048+pos.x]=value;
        })msl").pipeline("token_streams");
    }
    int n=ids.shape(0);
    shared_ptr<Plan> prompt;
    auto& plan=n>4?prompt:program.plans.at(n-1);
    if(!plan){
        auto args=bits?vector<Binding>{in(0),in(1),in(2),in(3),out(0)}:vector<Binding>{in(0),in(1),out(0)};
        plan=make_shared<Plan>(vector<Dispatch>{
            {program.kernel,{8,size_t(n),1},{256,1,1},args}
        },initializer_list<size_t>{});
    }
    if(bits) return A({n,2048*Streams},dtype,plan,{ids,weight,*scales,*biases});
    return A({n,2048*Streams},dtype,plan,{ids,weight});
}

template<int Streams=4>
inline A token_streams(const Weights& w,const A& ids){
    auto p=w.root+"embed_tokens";
    auto& weight=w.at(p+".weight");
    if(weight.shape(0)!=248320) throw invalid_argument("Unexpected vocabulary size");
    auto format=w.formats.find(p);
    if(format==w.formats.end()) return embedding_rows<Streams>(ids,weight);
    auto [group,bits]=format->second;
    return embedding_rows<Streams>(ids,weight,group,bits,&w.at(p+".scales"),&w.at(p+".biases"));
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
    return A({n,2048},gbr::float16,plan,{
        A(packed.w.begin(),{n,256},gbr::uint32),A(packed.s.begin(),{n,64},gbr::uint16),
        A(packed.b.begin(),{n,64},gbr::uint16),w.at(w.ple+"ngram_embedding.weight_scale")});
}
}
