#pragma once
#include "kv_pack.h"
#include "rattle/decode.h"
#include "metal_plan.h"

namespace native {
// Each row stores 256 signed bytes and eight binary16 scales in half-sized slots.
inline constexpr int packed_width=136;
inline A pack_kv(const A& rows){
    static auto kernel=Library(kv_pack_source).pipeline("kv_pack");
    int n=rows.shape(2);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(n)*2,1,1},{256,1,1},{in(0),out(0)}}
    },initializer_list<size_t>{});
    return A({1,2,n,packed_width},gbr::float16,plan,{gbr::contiguous(rows)});
}

inline string kv_source(bool packed){
    return string(packed?"#define KV8 1\n":"#define KV8 0\n")+R"msl(
    #include <metal_stdlib>
    using namespace metal;
    template<typename Value,typename Code,uint width>
    inline Value load_kv(device const half* row,uint i){
        Value value;
    )msl"+string(rattle::kv_read)+R"msl(
        return value;
    }
    inline half kv_read(device const half* row,uint i){return load_kv<half,char,1>(row,i);}
    inline half2 kv_pair(device const half* row,uint i){return load_kv<half2,char2,2>(row,i);}
    )msl";
}
}
