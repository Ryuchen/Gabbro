#pragma once
#include "rattle/decode.h"
#include "gdn_gate.h"
#include "gdn_update.h"
#include "accepted_history.h"
#include "metal_plan.h"

inline vector<A> gdn_inputs(const A& qkv,const A& previous,const A& conv,
                            const A& log_a,const A& a,const A& bias,const A& b){
    using namespace native;
    int n=qkv.shape(0);
    auto plan=make_shared<Plan>(vector<Dispatch>{program::prepare_prompt(n)},initializer_list<size_t>{});
    return A::make_arrays({{1,n,16,128},{1,n,16,128},{1,n,32,128},{3,8192},a.shape(),b.shape()},
        {gbr::float16,gbr::float16,gbr::float16,gbr::float16,gbr::float32,gbr::float16},plan,
        {gbr::contiguous(qkv),gbr::contiguous(previous),conv,log_a,a,bias,b,A(n)});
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

inline vector<A> recurrent(const A& qkv,const A& previous,const A& conv,const A& log_a,
                           const A& a,const A& bias,const A& b,const A& initial,const A& z,const A& weight){
    int n=qkv.shape(0);
    static thread_local shared_ptr<Plan> plans[4];
    auto& plan=plans[n-1];
    if(!plan){
        Library lib("#include <metal_stdlib>\nusing namespace metal;\nconstant constexpr int n="+to_string(n)+R"msl(;
        #define GDN_WINDOW n
        )msl"+(n>1?"#define GDN_FACTORS\n":"")+R"msl(
        )msl"+gdn_update_source+gdn_gate_source);
        size_t rows=n;
        auto key=n>1?out(3):tmp(1);
        auto decay=n>1?out(5):tmp(4);
        vector<Binding> update{tmp(0),key,tmp(2),decay,tmp(5),in(7),tmp(3),out(1)};
        if(n>1) update.push_back(out(4));
        plan=make_shared<Plan>(vector<Dispatch>{
            program::prepare(rows,key,decay),
            {lib.pipeline("gdn_update"),{1,32,32},{32,4,1},std::move(update)},
            {lib.pipeline("gdn_gate"),{1,2,rows},{32,16,1},{tmp(3),in(8),in(9),out(2)}}
        },initializer_list<size_t>{rows*4096,n>1?0ul:4096ul,rows*8192,rows*8192,n>1?0ul:128ul,rows*64});
    }
    vector<gbr::Shape> shapes{{3,8192},{1,32,128,128},z.shape()};
    vector<gbr::Dtype> types{gbr::float16,gbr::float32,gbr::float16};
    if(n>1){
        shapes.insert(shapes.end(),{{n,16,128},{n-1,4096},a.shape()});
        types.insert(types.end(),{gbr::float16,gbr::float32,gbr::float32});
    }
    return A::make_arrays(shapes,types,plan,{qkv,previous,conv,log_a,a,bias,b,initial,z,weight});
}
}
