#pragma once
#include "rattle/decode.h"
#include "gdn_activation.h"
#include "gdn_gate.h"
#include "gdn_update.h"
#include "accepted_history.h"
#include "metal_plan.h"

// FP16 Qwen4 GDN. Each SIMD group owns one head and four channels per lane.
// Adjacent groups share convolution rows (r8) or gated norm heads (h16).
inline const string gdn_math=R"msl(
    inline half gdn_silu(half x){
        float e=1.f/(1.f+metal::precise::exp(abs(float(x))));
        return x*half(x<0?e:1.f-e);
    }
)msl";
inline vector<A> gdn_inputs(const A& qkv,const A& previous,const A& conv){
    using namespace native;
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    )msl"+gdn_math+R"msl(
    kernel void prepare_prompt(device const half* qkv,device const half* previous,device const half* conv,
        device const int& length,device half* q,device half* k,device half* v,device half* history,
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]){
        if(thread_position_in_grid.y>=uint(length)) return;
    )msl"+string(rattle::gdn_prepare)+"}").pipeline("prepare_prompt");
    int n=qkv.shape(0);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,size_t((n+7)/8),64},{32,8,1},{in(0),in(1),in(2),in(3),out(0),out(1),out(2),out(3)}}
    },initializer_list<size_t>{});
    return A::make_arrays({{1,n,16,128},{1,n,16,128},{1,n,32,128},{3,8192}},
        vector<gbr::Dtype>(4,gbr::float16),plan,{gbr::contiguous(qkv),gbr::contiguous(previous),conv,A(n)});
}

inline A gdn_output(const A& y,const A& z,const A& weight){
    using namespace native;
    static auto kernel=Library(gdn_gate_source).pipeline("gdn_gate");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,2,size_t(z.shape(0))},{32,16,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(z.shape(),gbr::float16,plan,{gbr::contiguous(y),gbr::contiguous(z),weight});
}

inline vector<A> gdn_update(const A& q,const A& k,const A& v,const A& decay,const A& beta,
                            const A& state,vector<A>* checkpoints=nullptr){
    using namespace native;
    static auto kernel=Library(gdn_update_source).pipeline("gdn_update");
    int n=q.shape(1);
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,32,32},{32,4,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),in(7),out(0),out(1)}}
    },initializer_list<size_t>{});
    auto result=A::make_arrays({v.shape(),{checkpoints?n:1,32,128,128}},{v.dtype(),state.dtype()},plan,
        {gbr::contiguous(q),gbr::contiguous(k),gbr::contiguous(v),gbr::contiguous(decay),gbr::contiguous(beta),
         gbr::contiguous(state),A(n),A(int(checkpoints!=nullptr))});
    if(checkpoints){
        auto states=gbr::split(result[1],n,0);
        checkpoints->assign(states.begin(),states.end()-1);
        result[1]=states.back();
    }
    return result;
}

namespace native {
inline vector<A> activations(const A& log_a,const A& a,const A& bias,const A& b){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=a.shape(0);
    shared_ptr<Plan> prompt;
    auto& plan=n<=4?plans.at(n-1):prompt;
    if(!plan){
        static auto gate=Library(gdn_activation_source).pipeline("gdn_activation");
        plan=make_shared<Plan>(vector<Dispatch>{
            {gate,{1,size_t(n),1},{32,1,1},{in(0),in(1),in(2),in(3),out(0),out(1)}}
        },initializer_list<size_t>{});
    }
    return A::make_arrays({a.shape(),b.shape()},{gbr::float32,gbr::float16},plan,{log_a,a,bias,b});
}

inline A accepted_history(const A& previous,const A& qkv,int keep){
    if(keep>=3) return rows(qkv,keep-3,keep);
    static auto kernel=Library(accepted_history_source).pipeline("accepted_history");
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{24,1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A({3,8192},gbr::float16,plan,{previous,qkv,A(keep)});
}

inline A recover_state(const A& initial,const A& k,const A& decay,const A& factors,int keep){
    static thread_local shared_ptr<Plan> plans[3];
    auto& plan=plans[keep-1];
    if(!plan){
        Library lib("#include <metal_stdlib>\nusing namespace metal;\nconstant constexpr uint keep="+to_string(keep)+R"msl(;
        kernel void recover_state(device const float* initial,device const half* k,device const float* decay,
            device const float* factors,device float* states,uint index [[thread_position_in_grid]]){
        )msl"+rattle::recover_state+"}");
        plan=make_shared<Plan>(vector<Dispatch>{
            {lib.pipeline("recover_state"),{2048,1,1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}}
        },initializer_list<size_t>{});
    }
    return A(initial.shape(),gbr::float32,plan,{initial,k,decay,factors});
}

inline vector<A> recurrent(const A& qkv,const A& previous,const A& conv,const A& decay,
                           const A& beta,const A& initial,const A& z,const A& weight){
    int n=qkv.shape(0);
    static thread_local shared_ptr<Plan> plans[4];
    auto& plan=plans[n-1];
    if(!plan){
        Library lib("#include <metal_stdlib>\nusing namespace metal;\nconstant constexpr int n="+to_string(n)+R"msl(;
        )msl"+gdn_math+R"msl(
        kernel void prepare(device const half* qkv,device const half* previous,device const half* conv,
            device half* q,device half* k,device half* v,device half* history,
            uint3 thread_position_in_grid [[thread_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]){
            constexpr int length=n;
        )msl"+string(rattle::gdn_prepare)+R"msl(
        }
        #define GDN_WINDOW n
        )msl"+(n>1?"#define GDN_FACTORS\n":"")+R"msl(
        )msl"+gdn_update_source+gdn_gate_source);
        size_t rows=n;
        auto key=n>1?out(3):tmp(1);
        vector<Binding> update{tmp(0),key,tmp(2),in(3),in(4),in(5),tmp(3),out(1)};
        if(n>1) update.push_back(out(4));
        plan=make_shared<Plan>(vector<Dispatch>{
            {lib.pipeline("prepare"),{1,1,64},{32,rows,1},{in(0),in(1),in(2),tmp(0),key,tmp(2),out(0)}},
            {lib.pipeline("gdn_update"),{1,32,32},{32,4,1},std::move(update)},
            {lib.pipeline("gdn_gate"),{1,2,rows},{32,16,1},{tmp(3),in(6),in(7),out(2)}}
        },initializer_list<size_t>{rows*4096,n>1?0ul:4096ul,rows*8192,rows*8192});
    }
    vector<gbr::Shape> shapes{{3,8192},{1,32,128,128},z.shape()};
    vector<gbr::Dtype> types{gbr::float16,gbr::float32,gbr::float16};
    if(n>1){
        shapes.insert(shapes.end(),{{n,16,128},{n-1,4096}});
        types.insert(types.end(),{gbr::float16,gbr::float32});
    }
    return A::make_arrays(shapes,types,plan,{qkv,previous,conv,decay,beta,initial,z,weight});
}
}
