#pragma once
#include "rattle/decode.h"
#include "gate_heads.h"
#include "rotate_heads.h"
#include "metal_plan.h"

namespace native {
// Qwen4 uses FP32 reciprocal(pow(1e7, j/32)). CPU powf rounds six entries differently.
inline const A& rope_frequencies(){
    static const A freq({
        0x1p+0f,0x1.356658p-1f,0x1.75f036p-2f,0x1.c3f06ap-3f,
        0x1.111aeep-3f,0x1.4a12aep-4f,0x1.8eec7ep-5f,0x1.e222eep-6f,
        0x1.235a72p-6f,0x1.6020a4p-7f,0x1.a99428p-8f,0x1.012cfap-8f,
        0x1.36d21ap-9f,0x1.77a7dap-10f,0x1.c603c4p-11f,0x1.125c04p-11f,
        0x1.4b96cp-12f,0x1.90c182p-13f,0x1.e459c8p-14f,0x1.24b0fcp-14f,
        0x1.61bea2p-15f,0x1.ab8882p-16f,0x1.025b56p-16f,0x1.383f88p-17f,
        0x1.796182p-18f,0x1.c8198cp-19f,0x1.139e94p-19f,0x1.4d1c98p-20f,
        0x1.9298aep-21f,0x1.e69336p-22f,0x1.26091cp-22f,0x1.635e88p-23f
    },{32},gbr::float32);
    return freq;
}

template<int Heads=0,int Row=0,int Pitch=0,class... Position>
inline A rms(const A& x,const A& weight,const Position&... start){
    constexpr bool Rotate=sizeof...(start)==1;
    static_assert(sizeof...(start)<=1);
    static_assert(!Rotate || Heads>0);
    static auto kernel=Library("#define ROTATE "+to_string(Rotate)+"\n#define ROW "+to_string(Row)+"\n#define PITCH "+to_string(Pitch)+"\n"+R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void attention_rms(device const half* x,device const float* scale,device half* y,
        #if ROTATE
        device const float* freq,device const uint& offset,
        #endif
        uint lane [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]],
        uint3 groups [[threadgroups_per_grid]],uint3 size [[threads_per_threadgroup]]){
        #if !ROTATE
        constexpr uint offset=0;
        constexpr float freq[32]={};
        #endif
    )msl"+string(rattle::attention_rms)+R"msl(
    })msl").pipeline("attention_rms");
    size_t width=weight.size();
    if constexpr(Heads){
        static_assert(Row>=Heads*Pitch);
        if(x.ndim()!=2 || x.shape(1)!=Row || width>Pitch || x.dtype()!=gbr::float16)
            throw invalid_argument("Unexpected head projection shape");
    }
    auto shape=Heads?gbr::Shape{1,Heads,x.shape(0),int(width)}:x.shape();
    vector<A> inputs{gbr::contiguous(x),weight};
    vector<Binding> bindings{in(0),in(1),out(0)};
    if constexpr(Rotate){
        inputs.insert(inputs.end(),{rope_frequencies(),start...});
        bindings.insert(bindings.end(),{in(2),in(3)});
    }
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{Heads?size_t(x.shape(0)):x.size()/width,Heads?size_t(Heads):1u,1},{width/4,1,1},std::move(bindings)}
    },initializer_list<size_t>{});
    return A(shape,gbr::float16,plan,std::move(inputs));
}

inline A rope(const A& x,const A& freq,const A& offset,int stride){
    static auto kernel=Library(rotate_heads_source).pipeline("rotate_heads");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(2)),size_t(x.shape(1)),1},{size_t(x.shape(3)),1,1},
         {in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{x,freq,offset,A(stride)});
}

inline A attention_gate(const A& query,const A& attended){
    static auto kernel=Library(gate_heads_source).pipeline("gate_heads");
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=query.shape(0);
    shared_ptr<Plan> prompt;
    auto& plan=n<=4?plans.at(n-1):prompt;
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{16,size_t(n),1},{256,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A({n,4096},gbr::float16,plan,{query,attended});
}
}
