#pragma once
#include "rattle/decode.h"
#include "kv_int8.h"

namespace native {
// A full initial chunk has no partial query or key tiles. Each SIMD pair
// sums the two 128-channel dot products before the online softmax.
inline A full_prompt_attention(const A& q,const A& k,const A& projection){
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        program::fused_prompt()
    },initializer_list<size_t>{});
    return A(q.shape(),gbr::float16,plan,{gbr::contiguous(q),gbr::contiguous(k),gbr::contiguous(projection)});
}

template<bool packed> inline A prompt_product(const A& q,const A& k,const A& v,const optional<A>& mask=nullopt){
    static auto lib=Library(rattle::msl::kv(packed)+rattle::msl::prompt_attention);
    static auto qk=lib.pipeline(rattle::msl::entry::prompt_qk),pv=lib.pipeline(rattle::msl::entry::prompt_pv),prob=lib.pipeline(rattle::msl::entry::prompt_prob);
    static auto masked=lib.pipeline(rattle::msl::entry::masked_qk),loop=lib.pipeline(rattle::msl::entry::long_prob);
    int n=q.shape(2),len=k.shape(2);
    // The first chunk can read the original [token, head * width] projection.
    bool projected=v.ndim()==2;
    unsigned pitch=projected?0:v.shape(3);
    bool masked_input=bool(mask);
    auto product_layout=[&](int head,int stride){
        int layout[]={n,len,head,stride,masked_input};
        return A(layout,{5},gbr::int32);
    };
    auto product=[&](auto kernel,const A& a,const A& b,const A& dims,int width,
                     size_t rows,size_t columns,int heads,const optional<A>& selection){
        vector<A> inputs{a,gbr::contiguous(b),dims};
        if(selection) inputs.push_back(gbr::contiguous(*selection));
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::attention_product(kernel,bool(selection),rows,columns)
        },initializer_list<size_t>{});
        return A({1,heads,n,width},gbr::float16,plan,inputs);
    };
    auto query_product=[&](const A& dims,bool use_mask,size_t rows,size_t columns,int heads){
        return product(use_mask?masked:qk,q,k,dims,len,rows,columns,heads,mask);
    };
    auto probabilities=[&](const A& scores,const A& dims,bool large,size_t threads){
        auto norm=make_shared<Plan>(vector<Dispatch>{
            program::prompt_prob(large?loop:prob,n,threads)
        },initializer_list<size_t>{});
        return A(scores.shape(),gbr::float16,norm,{scores,dims});
    };
    auto value_product=[&](const A& p,const A& dims,size_t rows,size_t columns,int width,int heads){
        return product(pv,p,v,dims,width,rows,columns,heads,nullopt);
    };
#include "rattle/prompt_layout.inc"
}

inline A prompt_attention(const A& q,const A& k,const A& v,const optional<A>& mask=nullopt){
    int pitch=k.shape(3);
    optional<A> result;
    auto packed_rows=[&]{result=prompt_product<true>(q,k,v,mask);};
    auto plain_rows=[&]{result=prompt_product<false>(q,k,v,mask);};
#include "rattle/kv_variant.inc"
    return std::move(result.value());
}
}
