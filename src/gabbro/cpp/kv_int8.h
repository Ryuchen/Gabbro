#pragma once
#include "kv_pack.h"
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
    inline half kv_read(device const half* row,uint i){
        #if KV8
        return half(reinterpret_cast<device const char*>(row)[i])*row[128+i/32];
        #else
        return row[i];
        #endif
    }
    inline half2 kv_pair(device const half* row,uint i){
        #if KV8
        return half2(reinterpret_cast<device const char2*>(row)[i/2])*row[128+i/32];
        #else
        return *reinterpret_cast<device const half2*>(row+i);
        #endif
    }
    )msl";
}
}
