#pragma once
#include "rattle/decode.h"
#include "kv_int8.h"

namespace native {
// A full initial chunk has no partial query or key tiles. Each SIMD pair
// sums the two 128-channel dot products before the online softmax.
inline A full_prompt_attention(const A& q,const A& k,const A& projection){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    [[max_total_threads_per_threadgroup(256)]] kernel void fused_prompt(device const half* q,device const half* k,device const half* v,
        device half* out,uint3 tile [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    )msl"+string(rattle::fused_prompt)+R"msl(
    })msl").pipeline("fused_prompt");
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{64,16,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(q.shape(),gbr::float16,plan,{gbr::contiguous(q),gbr::contiguous(k),gbr::contiguous(projection)});
}

template<bool packed> inline A prompt_product(const A& q,const A& k,const A& v,const optional<A>& mask=nullopt){
    static auto lib=Library(kv_source(packed)+R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    struct Dims {uint rows,length,value_head,value_row;};
    template<bool scores>
    inline void product(device const half* x,device const half* weights,device half* y,
                        constant Dims& d,uint3 tile,uint lane,device const bool* mask=nullptr){
    )msl"+string(rattle::prompt_product)+R"msl(
    }
    kernel void prompt_qk(device const half* q,device const half* k,constant Dims& d,device half* y,
                          uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        product<true>(q,k,y,d,tile,lane);
    }
    kernel void masked_qk(device const half* q,device const half* k,constant Dims& d,
                          device const bool* mask,device half* y,uint3 tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]){
        product<true>(q,k,y,d,tile,lane,mask);
    }
    kernel void prompt_pv(device const half* prob,device const half* v,constant Dims& d,device half* y,
                          uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        product<false>(prob,v,y,d,tile,lane);
    }
    kernel void prompt_prob(device const half* scores,constant Dims& d,device half* prob,
        uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]],
        uint count [[simdgroups_per_threadgroup]]){
    )msl"+string(rattle::prompt_prob)+R"msl(
    }
    kernel void long_prob(device const half* scores,constant Dims& d,device half* prob,
        uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    )msl"+string(rattle::long_prob)+R"msl(
    })msl");
    static auto qk=lib.pipeline("prompt_qk"),pv=lib.pipeline("prompt_pv"),prob=lib.pipeline("prompt_prob");
    static auto masked=lib.pipeline("masked_qk"),loop=lib.pipeline("long_prob");
    int n=q.shape(2),len=k.shape(2);
    // The first chunk can read the original [token, head * width] projection.
    bool projected=v.ndim()==2;
    int layout[]={n,len,projected?256:len*v.shape(3),projected?512:v.shape(3)};
    A dims(layout,{4},gbr::int32);
    auto mul=[&](auto kernel,const A& a,const A& b,int width,const optional<A>& selection){
        vector<A> inputs{a,gbr::contiguous(b),dims};
        vector<Binding> bindings{in(0),in(1),in(2)};
        if(selection){
            inputs.push_back(gbr::contiguous(*selection));
            bindings.push_back(in(3));
        }
        bindings.push_back(out(0));
        auto plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{size_t(width+15)/16,size_t(n+15)/16,16},{32,1,1},bindings}
        },initializer_list<size_t>{});
        return A({1,16,n,width},gbr::float16,plan,inputs);
    };
    auto scores=mul(mask?masked:qk,q,k,len,mask);
    auto norm=make_shared<Plan>(vector<Dispatch>{
        {len>4096?loop:prob,{size_t(n)*16,1,1},{size_t(min(4096,len)+127)/128*32,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    A p(scores.shape(),gbr::float16,norm,{scores,dims});
    return mul(pv,p,v,256,nullopt);
}

inline A prompt_attention(const A& q,const A& k,const A& v,const optional<A>& mask=nullopt){
    return k.shape(3)==packed_width?prompt_product<true>(q,k,v,mask):prompt_product<false>(q,k,v,mask);
}
}
