#pragma once
#include "metal_plan.h"

namespace native {
// Each row stores 256 signed bytes and eight binary16 scales in half-sized slots.
inline constexpr int packed_width=136;
inline A pack_kv(const A& rows){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void kv_pack(device const half* x,device half* out,
        uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
        float v=float(x[row*256+i]);
        float peak=simd_max(abs(v));
        half scale=half(max(peak/127.f,0x1p-14f));
        device half* dst=out+row*136;
        if(i%32==0) dst[128+i/32]=scale;
        reinterpret_cast<device char*>(dst)[i]=char(clamp(rint(v/float(scale)),-127.f,127.f));
    })msl").pipeline("kv_pack");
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
