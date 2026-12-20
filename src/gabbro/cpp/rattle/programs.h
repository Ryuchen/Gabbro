#pragma once
namespace native::program {
inline constexpr char activation[] = R"msl(
#include <metal_stdlib>
using namespace metal;

inline half hc_gate(half x){
    float e=1.f/(1.f+metal::precise::exp(abs(float(x))));
    return half(x<0?e:1.f-e);
}
inline half gdn_silu(half x){return x*hc_gate(x);}

inline half hc_epilogue(half value){
    auto v3 = float(value);
    auto v2 = (v3 * as_type<float>(1048576000u));
    auto v1 = float(half(v2));
    auto v5 = float(hc_gate(half(v1)));
    auto v4 = (v1 * v5);
    return half(v4);
}
)msl";
inline Library& library(){
    static Library lib(R"msl(
#include <metal_stdlib>
using namespace metal;

inline half hc_gate(half x){
    float e=1.f/(1.f+metal::precise::exp(abs(float(x))));
    return half(x<0?e:1.f-e);
}
inline half gdn_silu(half x){return x*hc_gate(x);}


inline half ple_activation(half dot,half divisor){
    half g=dot/divisor;
    g=sign(g)*precise::sqrt(max(abs(g),half(1e-6f)));
    auto s=1/(1+precise::exp(abs(g)));
    return g<0?s:1-s;
}
inline half ple_silu(half z){
    auto s=1/(1+precise::exp(abs(z)));
    return half(z<0?s:1-s)*z;
}

kernel void normalized_embedding(device const half* x, device float* y, uint t [[thread_index_in_threadgroup]]){
threadgroup float partial[16]; float4 values=float4(*(device const half4*)(x+4*t));
    auto v1 = as_type<float>(0u);
    auto v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 4u; v2 += 1u) {
        auto v5 = float(values[v2]);
        auto v6 = v1;
        auto v7 = (v5 * v5);
        v1 = (v6 + v7);
    }
    auto v3 = simd_sum(v1);
    auto v9 = (t % 32u);
    auto v8 = (v9 == 0u);
    if (v8) {
        auto v10 = (t / 32u);
        partial[v10]=float(v3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v13 = (t < 32u);
    if (v13) {
        auto v14 = as_type<float>(0u);
        auto v16 = (t < 16u);
        if (v16) {
            auto v17 = float(partial[t]);
            v14 = v17;
        }
        auto v15 = simd_sum(v14);
        auto v18 = (t == 0u);
        if (v18) {
            auto v20 = (v15 + as_type<float>(730643660u));
            auto v19 = precise::rsqrt(v20);
            partial[0u]=float(v19);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v23 = (t * 4u);
    auto v24 = float(partial[0u]);
    *(device float4*)(y+v23)=values*v24;
}
kernel void label_probabilities(device const half* logits, device const uint* ids, device const uint& count, device float* out, uint t [[thread_index_in_threadgroup]]){
float4 values=-INFINITY; float4 masses;
    auto v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 4u; v2 += 1u) {
        auto v8 = (t * 4u);
        auto v7 = (v8 + v2);
        auto v9 = (v7 < uint(count));
        if (v9) {
            auto v10 = v2;
            auto v11 = float(logits[ids[v7]]);
            values[v10]=float(v11);
        }
    }
    auto v15 = float(values[0u]);
    auto v16 = float(values[1u]);
    auto v14 = max(v15,v16);
    auto v18 = float(values[2u]);
    auto v19 = float(values[3u]);
    auto v17 = max(v18,v19);
    auto v13 = max(v14,v17);
    auto v3 = simd_max(v13);
    auto v4 = as_type<float>(0u);
    v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 4u; v2 += 1u) {
        auto v23 = float(values[v2]);
        auto v22 = (v23 - v3);
        auto v21 = fast::exp(v22);
        masses[v2]=float(v21);
        v4 = (v4 + v21);
    }
    auto v25 = simd_sum(v4);
    auto v5 = (as_type<float>(1065353216u) / v25);
    v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 4u; v2 += 1u) {
        auto v28 = (t * 4u);
        auto v27 = (v28 + v2);
        auto v29 = (v27 < uint(count));
        if (v29) {
            auto v31 = float(masses[v2]);
            auto v30 = (v31 * v5);
            out[v27]=float(v30);
        }
    }
}
kernel void expand_ple(device const uchar* data, device const bfloat* scales, device const bfloat* biases, device const half* multiplier, device half* y, uint i [[thread_position_in_grid]]){

    auto v4 = (i / 2u);
    auto v3 = uint(data[v4]);
    auto v6 = (i % 2u);
    auto v5 = (v6 * 4u);
    auto v2 = (v3 >> v5);
    auto v1 = (v2 & 15u);
    auto v9 = (i / 32u);
    auto v8 = float(bfloat(scales[v9]*uchar(v1)+biases[v9]));
    auto v7 = float(half(v8)*multiplier[0]);
    y[i]=half(v7);
}
kernel void hc_activate(device const half* down, device half* activated, uint3 thread_position_in_grid [[thread_position_in_grid]]){

    auto v3 = float(down[thread_position_in_grid.x]);
    auto v2 = (v3 * as_type<float>(1048576000u));
    auto v1 = float(half(v2));
    auto v5 = float(hc_gate(half(v1)));
    auto v4 = (v1 * v5);
    activated[thread_position_in_grid.x]=half(v4);
}
kernel void hc_mix(device const half* x, device const half* up, device const half* injection, device half* mixed, device half* scale, uint3 thread_position_in_grid [[thread_position_in_grid]]){
{

    auto v2 = as_type<float>(0u);
    auto v3 = 0u;
    #pragma clang loop unroll(full)
    for (; v3 < 4u; v3 += 1u) {
        auto v7 = (thread_position_in_grid.y * 8192u);
        auto v8 = (v3 * 2048u);
        auto v6 = (v7 + v8);
        auto v5 = (v6 + thread_position_in_grid.x);
        auto v10 = v2;
        auto v14 = float(up[v5]);
        auto v13 = float(hc_gate(half(v14)));
        auto v15 = float(x[v5]);
        auto v12 = (v13 * v15);
        auto v11 = float(half(v12));
        auto v9 = float(half(v10) + half(v11));
        v2 = v9;
    }
    auto v17 = (thread_position_in_grid.y * 2048u);
    auto v16 = (v17 + thread_position_in_grid.x);
    auto v18 = (v2 * as_type<float>(1048576000u));
    mixed[v16]=half(v18);
}
{

    auto v2 = (thread_position_in_grid.x < 4u);
    if (v2) {
        auto v4 = (thread_position_in_grid.y * 4u);
        auto v3 = (v4 + thread_position_in_grid.x);
        auto v9 = float(injection[v3]);
        auto v8 = (v9 * as_type<float>(1048576000u));
        auto v7 = float(half(v8));
        auto v6 = float(hc_gate(half(v7)));
        auto v5 = (as_type<float>(1073741824u) * v6);
        scale[v3]=half(v5);
    }
}
}
kernel void hc_final(device const half* x, device const half* up, device half* mixed, uint3 thread_position_in_grid [[thread_position_in_grid]]){

    auto v2 = as_type<float>(0u);
    auto v3 = 0u;
    #pragma clang loop unroll(full)
    for (; v3 < 4u; v3 += 1u) {
        auto v7 = (thread_position_in_grid.y * 8192u);
        auto v8 = (v3 * 2048u);
        auto v6 = (v7 + v8);
        auto v5 = (v6 + thread_position_in_grid.x);
        auto v10 = v2;
        auto v14 = float(up[v5]);
        auto v13 = float(hc_gate(half(v14)));
        auto v15 = float(x[v5]);
        auto v12 = (v13 * v15);
        auto v11 = float(half(v12));
        auto v9 = float(half(v10) + half(v11));
        v2 = v9;
    }
    auto v17 = (thread_position_in_grid.y * 2048u);
    auto v16 = (v17 + thread_position_in_grid.x);
    auto v18 = (v2 * as_type<float>(1048576000u));
    mixed[v16]=half(v18);
}
kernel void hc_residual(device const half* h, device const half* branch, device const half* scale, device half* out, uint3 thread_position_in_grid [[thread_position_in_grid]]){

    auto v4 = (thread_position_in_grid.x / 8192u);
    auto v3 = (v4 * 2048u);
    auto v5 = (thread_position_in_grid.x % 2048u);
    auto v1 = (v3 + v5);
    auto v7 = float(branch[v1]);
    auto v9 = (thread_position_in_grid.x / 2048u);
    auto v8 = float(scale[v9]);
    auto v6 = (v7 * v8);
    auto v2 = float(half(v6));
    auto v11 = float(h[thread_position_in_grid.x]);
    auto v10 = (v11 + v2);
    out[thread_position_in_grid.x]=half(v10);
}
kernel void hc_chunk(device const half* h, device const half* branch, device const half* scale, device const uint& start, device half* out, uint3 thread_position_in_grid [[thread_position_in_grid]]){
h+=start*8192; scale+=start*4; out+=start*8192;

    auto v4 = (thread_position_in_grid.x / 8192u);
    auto v3 = (v4 * 2048u);
    auto v5 = (thread_position_in_grid.x % 2048u);
    auto v1 = (v3 + v5);
    auto v7 = float(branch[v1]);
    auto v9 = (thread_position_in_grid.x / 2048u);
    auto v8 = float(scale[v9]);
    auto v6 = (v7 * v8);
    auto v2 = float(half(v6));
    auto v11 = float(h[thread_position_in_grid.x]);
    auto v10 = (v11 + v2);
    out[thread_position_in_grid.x]=half(v10);
}
kernel void hc_group(device const half* x, device const float* scale, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
constexpr uint width=2048; uint scale_base=row%4*width,output_row=row;
threadgroup float partial[32];
    auto v6 = as_type<float>(0u);
    auto v7 = (lane * 4u);
    while (v7 < width) {
        auto v12 = 0u;
        #pragma clang loop unroll(full)
        for (; v12 < 4u; v12 += 1u) {
            auto v17 = (row * width);
            auto v16 = (v17 + v7);
            auto v15 = (v16 + v12);
            auto v14 = float(x[v15]);
            auto v18 = metal::fma(v14, v14, v6);
            v6 = v18;
        }
        auto v19 = v7;
        auto v20 = (threads * 4u);
        v7 = (v19 + v20);
    }
    auto v8 = simd_sum(v6);
    auto v22 = (lane % 32u);
    auto v21 = (v22 == 0u);
    if (v21) {
        auto v23 = (lane / 32u);
        partial[v23]=float(v8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v26 = (lane < 32u);
    if (v26) {
        auto v27 = as_type<float>(0u);
        auto v30 = (threads / 32u);
        auto v29 = (lane < v30);
        if (v29) {
            auto v31 = float(partial[lane]);
            v27 = v31;
        }
        auto v28 = simd_sum(v27);
        auto v32 = (lane == 0u);
        if (v32) {
            auto v36 = float(width);
            auto v35 = (v28 / v36);
            auto v34 = (v35 + as_type<float>(897988541u));
            auto v33 = precise::rsqrt(v34);
            partial[0u]=float(v33);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v9 = float(partial[0u]);
    auto v10 = lane;
    while (v10 < width) {
        auto v41 = (output_row * width);
        auto v40 = (v41 + v10);
        auto v46 = (row * width);
        auto v45 = (v46 + v10);
        auto v44 = float(x[v45]);
        auto v43 = (v44 * v9);
        auto v48 = (scale_base + v10);
        auto v47 = float(scale[v48]);
        auto v42 = (v43 * v47);
        out[v40]=half(v42);
        v10 = (v10 + threads);
    }
}
kernel void hc_group_float(device const float* x, device const float* scale, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
constexpr uint width=2048; uint scale_base=row%4*width,output_row=row;
threadgroup float partial[32];
    auto v6 = as_type<float>(0u);
    auto v7 = (lane * 4u);
    while (v7 < width) {
        auto v12 = 0u;
        #pragma clang loop unroll(full)
        for (; v12 < 4u; v12 += 1u) {
            auto v17 = (row * width);
            auto v16 = (v17 + v7);
            auto v15 = (v16 + v12);
            auto v14 = float(x[v15]);
            auto v18 = metal::fma(v14, v14, v6);
            v6 = v18;
        }
        auto v19 = v7;
        auto v20 = (threads * 4u);
        v7 = (v19 + v20);
    }
    auto v8 = simd_sum(v6);
    auto v22 = (lane % 32u);
    auto v21 = (v22 == 0u);
    if (v21) {
        auto v23 = (lane / 32u);
        partial[v23]=float(v8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v26 = (lane < 32u);
    if (v26) {
        auto v27 = as_type<float>(0u);
        auto v30 = (threads / 32u);
        auto v29 = (lane < v30);
        if (v29) {
            auto v31 = float(partial[lane]);
            v27 = v31;
        }
        auto v28 = simd_sum(v27);
        auto v32 = (lane == 0u);
        if (v32) {
            auto v36 = float(width);
            auto v35 = (v28 / v36);
            auto v34 = (v35 + as_type<float>(897988541u));
            auto v33 = precise::rsqrt(v34);
            partial[0u]=float(v33);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v9 = float(partial[0u]);
    auto v10 = lane;
    while (v10 < width) {
        auto v41 = (output_row * width);
        auto v40 = (v41 + v10);
        auto v46 = (row * width);
        auto v45 = (v46 + v10);
        auto v44 = float(x[v45]);
        auto v43 = (v44 * v9);
        auto v48 = (scale_base + v10);
        auto v47 = float(scale[v48]);
        auto v42 = (v43 * v47);
        out[v40]=half(v42);
        v10 = (v10 + threads);
    }
}
kernel void ple_gate(device const half* hidden, device const half* keys, device const half* values, device const float* query_scale, device const float* key_scale, device const half& divisor, device half* gated, uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]){
threadgroup float2 squares[16]; threadgroup half sums[16];
    auto v12 = (group.x * 2048u);
    auto v13 = (tid * 4u);
    auto v3 = (v12 + v13);
    auto v14 = (group.y * 8192u);
    auto v4 = (v14 + v3);
    auto v5 = as_type<float>(0u);
    auto v6 = as_type<float>(0u);
    auto v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 4u; v7 += 1u) {
        auto v18 = (v4 + v7);
        auto v16 = float(hidden[v18]);
        auto v19 = (v4 + v7);
        auto v17 = float(keys[v19]);
        auto v20 = v5;
        auto v21 = (v16 * v16);
        v5 = (v20 + v21);
        auto v22 = v6;
        auto v23 = (v17 * v17);
        v6 = (v22 + v23);
    }
    auto v8 = simd_sum(v5);
    auto v9 = simd_sum(v6);
    auto v25 = (tid % 32u);
    auto v24 = (v25 == 0u);
    if (v24) {
        auto v26 = (tid / 32u);
        squares[v26]=float2(v8,v9);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v29 = (tid < 32u);
    if (v29) {
        auto v30 = as_type<float>(0u);
        auto v31 = as_type<float>(0u);
        auto v34 = (tid < 16u);
        if (v34) {
            auto v35 = squares[tid].x;
            v30 = v35;
            auto v36 = squares[tid].y;
            v31 = v36;
        }
        auto v32 = simd_sum(v30);
        auto v33 = simd_sum(v31);
        auto v37 = (tid == 0u);
        if (v37) {
            auto v40 = (v32 / as_type<float>(1157627904u));
            auto v39 = (v40 + as_type<float>(897988541u));
            auto v38 = precise::rsqrt(v39);
            auto v43 = (v33 / as_type<float>(1157627904u));
            auto v42 = (v43 + as_type<float>(897988541u));
            auto v41 = precise::rsqrt(v42);
            squares[0u]=float2(v38,v41);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v10 = as_type<float>(0u);
    v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 4u; v7 += 1u) {
        auto v52 = (v4 + v7);
        auto v51 = float(hidden[v52]);
        auto v53 = squares[0u].x;
        auto v50 = (v51 * v53);
        auto v55 = (v3 + v7);
        auto v54 = float(query_scale[v55]);
        auto v49 = (v50 * v54);
        auto v47 = float(half(v49));
        auto v59 = (v4 + v7);
        auto v58 = float(keys[v59]);
        auto v60 = squares[0u].y;
        auto v57 = (v58 * v60);
        auto v62 = (v3 + v7);
        auto v61 = float(key_scale[v62]);
        auto v56 = (v57 * v61);
        auto v48 = float(half(v56));
        auto v64 = v10;
        auto v66 = (v47 * v48);
        auto v65 = float(half(v66));
        auto v63 = float(half(v64) + half(v65));
        v10 = v63;
    }
    auto v11 = float(simd_sum(half(v10)));
    auto v68 = (tid % 32u);
    auto v67 = (v68 == 0u);
    if (v67) {
        auto v69 = (tid / 32u);
        sums[v69]=half(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v72 = (tid < 32u);
    if (v72) {
        auto v73 = as_type<float>(0u);
        auto v75 = (tid < 16u);
        if (v75) {
            auto v76 = float(sums[tid]);
            v73 = v76;
        }
        auto v74 = float(simd_sum(half(v73)));
        auto v77 = (tid == 0u);
        if (v77) {
            auto v78 = float(ple_activation(half(v74),divisor));
            sums[0u]=half(v78);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 4u; v7 += 1u) {
        auto v82 = (v4 + v7);
        auto v84 = float(sums[0u]);
        auto v88 = (group.y * 2048u);
        auto v89 = (tid * 4u);
        auto v87 = (v88 + v89);
        auto v86 = (v87 + v7);
        auto v85 = float(values[v86]);
        auto v83 = (v84 * v85);
        gated[v82]=half(v83);
    }
}
kernel void ple_temporal(device const half* h, device const half* gated, device const half* x, device const half* previous, device const half* weights, device half* y, device half* window, uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]){

    auto v8 = (gid.y * 8192u);
    auto v3 = (v8 + gid.x);
    auto v4 = 0u;
    auto v9 = (grid.y > 4u);
    if (v9) {
        v4 = grid.y;
    }
    auto v10 = (gid.y == 0u);
    if (v10) {
        auto v11 = v4;
        for (; v11 < 9u; v11 += 1u) {
            auto v15 = (v11 - v4);
            auto v14 = (v15 * 8192u);
            auto v13 = (v14 + gid.x);
            auto v18 = (v11 * 8192u);
            auto v17 = (v18 + gid.x);
            auto v16 = float(previous[v17]);
            window[v13]=half(v16);
        }
    }
    auto v21 = (gid.y + 9u);
    auto v20 = (v21 >= v4);
    if (v20) {
        auto v25 = (gid.y + 9u);
        auto v24 = (v25 - v4);
        auto v23 = (v24 * 8192u);
        auto v22 = (v23 + gid.x);
        auto v26 = float(x[v3]);
        window[v22]=half(v26);
    }
    auto v5 = as_type<float>(0u);
    auto v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v31 = (v6 * 3u);
        auto v29 = (gid.y + v31);
        auto v30 = as_type<float>(0u);
        auto v32 = (v29 < 9u);
        if (v32) {
            auto v35 = (v29 * 8192u);
            auto v34 = (v35 + gid.x);
            auto v33 = float(previous[v34]);
            v30 = v33;
        } else {
            auto v39 = (v29 - 9u);
            auto v38 = (v39 * 8192u);
            auto v37 = (v38 + gid.x);
            auto v36 = float(x[v37]);
            v30 = v36;
        }
        auto v40 = v5;
        auto v42 = v30;
        auto v45 = (gid.x * 4u);
        auto v44 = (v45 + v6);
        auto v43 = float(weights[v44]);
        auto v41 = (v42 * v43);
        v5 = (v40 + v41);
    }
    auto v46 = float(gated[v3]);
    auto v47 = float(ple_silu(half(v5)));
    auto v7 = float(half(v46) + half(v47));
    auto v49 = float(h[v3]);
    auto v48 = (v49 + v7);
    y[v3]=half(v48);
}
kernel void draft_norm(device const half* x, device const float* scale, device const uint2& layout, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
uint width=layout.x,scale_base=0,output_row=layout.y+row;
threadgroup float partial[32];
    auto v6 = as_type<float>(0u);
    auto v7 = (lane * 4u);
    while (v7 < width) {
        auto v12 = 0u;
        #pragma clang loop unroll(full)
        for (; v12 < 4u; v12 += 1u) {
            auto v17 = (row * width);
            auto v16 = (v17 + v7);
            auto v15 = (v16 + v12);
            auto v14 = float(x[v15]);
            auto v18 = metal::fma(v14, v14, v6);
            v6 = v18;
        }
        auto v19 = v7;
        auto v20 = (threads * 4u);
        v7 = (v19 + v20);
    }
    auto v8 = simd_sum(v6);
    auto v22 = (lane % 32u);
    auto v21 = (v22 == 0u);
    if (v21) {
        auto v23 = (lane / 32u);
        partial[v23]=float(v8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v26 = (lane < 32u);
    if (v26) {
        auto v27 = as_type<float>(0u);
        auto v30 = (threads / 32u);
        auto v29 = (lane < v30);
        if (v29) {
            auto v31 = float(partial[lane]);
            v27 = v31;
        }
        auto v28 = simd_sum(v27);
        auto v32 = (lane == 0u);
        if (v32) {
            auto v36 = float(width);
            auto v35 = (v28 / v36);
            auto v34 = (v35 + as_type<float>(897988541u));
            auto v33 = precise::rsqrt(v34);
            partial[0u]=float(v33);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v9 = float(partial[0u]);
    auto v10 = lane;
    while (v10 < width) {
        auto v41 = (output_row * width);
        auto v40 = (v41 + v10);
        auto v46 = (row * width);
        auto v45 = (v46 + v10);
        auto v44 = float(x[v45]);
        auto v43 = (v44 * v9);
        auto v48 = (scale_base + v10);
        auto v47 = float(scale[v48]);
        auto v42 = (v43 * v47);
        out[v40]=half(v42);
        v10 = (v10 + threads);
    }
}
kernel void draft_norm_float(device const float* x, device const float* scale, device const uint2& layout, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
uint width=layout.x,scale_base=0,output_row=layout.y+row;
threadgroup float partial[32];
    auto v6 = as_type<float>(0u);
    auto v7 = (lane * 4u);
    while (v7 < width) {
        auto v12 = 0u;
        #pragma clang loop unroll(full)
        for (; v12 < 4u; v12 += 1u) {
            auto v17 = (row * width);
            auto v16 = (v17 + v7);
            auto v15 = (v16 + v12);
            auto v14 = float(x[v15]);
            auto v18 = metal::fma(v14, v14, v6);
            v6 = v18;
        }
        auto v19 = v7;
        auto v20 = (threads * 4u);
        v7 = (v19 + v20);
    }
    auto v8 = simd_sum(v6);
    auto v22 = (lane % 32u);
    auto v21 = (v22 == 0u);
    if (v21) {
        auto v23 = (lane / 32u);
        partial[v23]=float(v8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v26 = (lane < 32u);
    if (v26) {
        auto v27 = as_type<float>(0u);
        auto v30 = (threads / 32u);
        auto v29 = (lane < v30);
        if (v29) {
            auto v31 = float(partial[lane]);
            v27 = v31;
        }
        auto v28 = simd_sum(v27);
        auto v32 = (lane == 0u);
        if (v32) {
            auto v36 = float(width);
            auto v35 = (v28 / v36);
            auto v34 = (v35 + as_type<float>(897988541u));
            auto v33 = precise::rsqrt(v34);
            partial[0u]=float(v33);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v9 = float(partial[0u]);
    auto v10 = lane;
    while (v10 < width) {
        auto v41 = (output_row * width);
        auto v40 = (v41 + v10);
        auto v46 = (row * width);
        auto v45 = (v46 + v10);
        auto v44 = float(x[v45]);
        auto v43 = (v44 * v9);
        auto v48 = (scale_base + v10);
        auto v47 = float(scale[v48]);
        auto v42 = (v43 * v47);
        out[v40]=half(v42);
        v10 = (v10 + threads);
    }
}
kernel void draft_add(device const half* projected, device const half* embedding, device half* h, uint i [[thread_position_in_grid]]){

    auto v2 = float(projected[i]);
    auto v6 = (i / 8192u);
    auto v5 = (v6 * 2048u);
    auto v7 = (i % 2048u);
    auto v4 = (v5 + v7);
    auto v3 = float(embedding[v4]);
    auto v1 = (v2 + v3);
    h[i]=half(v1);
}
kernel void route_permutation(device const uint* ids, device const int& count, device uint* tokens, device uint* inverse, device uint* experts, uint e [[thread_index_in_threadgroup]]){
constexpr uint GROUPED=0; int block_meta[1],block_count[1];
threadgroup atomic_uint cursor[256];
threadgroup uint totals[8];
threadgroup atomic_int local_count;
    auto v6 = (uint(GROUPED) == 1u);
    if (v6) {
        auto v7 = (e == 0u);
        if (v7) {
            atomic_store_explicit(&local_count,0,memory_order_relaxed);
        }
    }
    atomic_store_explicit(&cursor[e],0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v3 = e;
    for (; v3 < uint(count); v3 += 256u) {
        auto v13 = ids[v3];
        (void)(atomic_fetch_add_explicit(&cursor[v13],1u,memory_order_relaxed));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v4 = atomic_load_explicit(&cursor[e],memory_order_relaxed);
    auto v5 = simd_prefix_exclusive_sum(v4);
    auto v16 = (e % 32u);
    auto v15 = (v16 == 31u);
    if (v15) {
        auto v17 = (e / 32u);
        auto v18 = (v5 + v4);
        totals[v17]=v18;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v3 = 0u;
    while (true) {
        auto v22 = v3;
        auto v23 = (e / 32u);
        auto v21 = (v22 < v23);
        if (v21) {
            auto v24 = v5;
            auto v25 = totals[v3];
            v5 = (v24 + v25);
            v3 = (v3 + 1u);
        } else {
            break;
        }
    }
    auto v26 = (uint(GROUPED) == 1u);
    if (v26) {
        auto v27 = v5;
        while (true) {
            auto v29 = v27;
            auto v30 = (v5 + v4);
            auto v28 = (v29 < v30);
            if (v28) {
                auto v33 = uint(atomic_fetch_add_explicit(&local_count,1,memory_order_relaxed));
                auto v31 = (v33 * 3u);
                auto v34 = (v5 + v4);
                auto v32 = (v34 - v27);
                auto v35 = (v32 > 32u);
                if (v35) {
                    v32 = 32u;
                }
                block_meta[v31]=int(v27);
                auto v37 = (v31 + 1u);
                block_meta[v37]=int(e);
                auto v39 = (v31 + 2u);
                block_meta[v39]=int(v32);
                v27 = (v27 + 32u);
            } else {
                break;
            }
        }
    }
    atomic_store_explicit(&cursor[e],v5,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v43 = (uint(GROUPED) == 1u);
    if (v43) {
        auto v44 = (e == 0u);
        if (v44) {
            block_count[0]=atomic_load_explicit(&local_count,memory_order_relaxed);
        }
    }
    v3 = e;
    for (; v3 < uint(count); v3 += 256u) {
        auto v47 = ids[v3];
        auto v48 = atomic_fetch_add_explicit(&cursor[v47],1u,memory_order_relaxed);
        auto v49 = (uint(GROUPED) == 0u);
        if (v49) {
            experts[v48]=v47;
        }
        auto v51 = (v3 / 8u);
        tokens[v48]=v51;
        inverse[v3]=v48;
    }
}
kernel void route_blocks(device const uint* ids, device const int& count, device uint* tokens, device uint* inverse, device int* block_meta, device int* block_count, uint e [[thread_index_in_threadgroup]]){
constexpr uint GROUPED=1; uint experts[1];
threadgroup atomic_uint cursor[256];
threadgroup uint totals[8];
threadgroup atomic_int local_count;
    auto v6 = (uint(GROUPED) == 1u);
    if (v6) {
        auto v7 = (e == 0u);
        if (v7) {
            atomic_store_explicit(&local_count,0,memory_order_relaxed);
        }
    }
    atomic_store_explicit(&cursor[e],0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v3 = e;
    for (; v3 < uint(count); v3 += 256u) {
        auto v13 = ids[v3];
        (void)(atomic_fetch_add_explicit(&cursor[v13],1u,memory_order_relaxed));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v4 = atomic_load_explicit(&cursor[e],memory_order_relaxed);
    auto v5 = simd_prefix_exclusive_sum(v4);
    auto v16 = (e % 32u);
    auto v15 = (v16 == 31u);
    if (v15) {
        auto v17 = (e / 32u);
        auto v18 = (v5 + v4);
        totals[v17]=v18;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v3 = 0u;
    while (true) {
        auto v22 = v3;
        auto v23 = (e / 32u);
        auto v21 = (v22 < v23);
        if (v21) {
            auto v24 = v5;
            auto v25 = totals[v3];
            v5 = (v24 + v25);
            v3 = (v3 + 1u);
        } else {
            break;
        }
    }
    auto v26 = (uint(GROUPED) == 1u);
    if (v26) {
        auto v27 = v5;
        while (true) {
            auto v29 = v27;
            auto v30 = (v5 + v4);
            auto v28 = (v29 < v30);
            if (v28) {
                auto v33 = uint(atomic_fetch_add_explicit(&local_count,1,memory_order_relaxed));
                auto v31 = (v33 * 3u);
                auto v34 = (v5 + v4);
                auto v32 = (v34 - v27);
                auto v35 = (v32 > 32u);
                if (v35) {
                    v32 = 32u;
                }
                block_meta[v31]=int(v27);
                auto v37 = (v31 + 1u);
                block_meta[v37]=int(e);
                auto v39 = (v31 + 2u);
                block_meta[v39]=int(v32);
                v27 = (v27 + 32u);
            } else {
                break;
            }
        }
    }
    atomic_store_explicit(&cursor[e],v5,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v43 = (uint(GROUPED) == 1u);
    if (v43) {
        auto v44 = (e == 0u);
        if (v44) {
            block_count[0]=atomic_load_explicit(&local_count,memory_order_relaxed);
        }
    }
    v3 = e;
    for (; v3 < uint(count); v3 += 256u) {
        auto v47 = ids[v3];
        auto v48 = atomic_fetch_add_explicit(&cursor[v47],1u,memory_order_relaxed);
        auto v49 = (uint(GROUPED) == 0u);
        if (v49) {
            experts[v48]=v47;
        }
        auto v51 = (v3 / 8u);
        tokens[v48]=v51;
        inverse[v3]=v48;
    }
}
kernel void prepare_prompt(device const half* qkv, device const half* previous, device const half* conv, device const half* log_a, device const half* a, device const half* bias, device const half* b, device const int& length, device half* q, device half* k, device half* v, device half* history, device float* decay, device half* beta, uint3 thread_position_in_grid [[thread_position_in_grid]]){
if(thread_position_in_grid.y>=uint(length)) return;
{
half channels[4];
    auto v7 = (thread_position_in_grid.z * 128u);
    auto v8 = (thread_position_in_grid.x * 4u);
    auto v4 = (v7 + v8);
    auto v5 = as_type<float>(0u);
    auto v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v10 = (v4 + v6);
        auto v11 = as_type<float>(0u);
        auto v12 = 0u;
        #pragma clang loop unroll(full)
        for (; v12 < 4u; v12 += 1u) {
            auto v15 = (thread_position_in_grid.y + v12);
            auto v16 = as_type<float>(0u);
            auto v17 = (v15 < 3u);
            if (v17) {
                auto v20 = (v15 * 8192u);
                auto v19 = (v20 + v10);
                auto v18 = float(previous[v19]);
                v16 = v18;
            } else {
                auto v24 = (v15 - 3u);
                auto v23 = (v24 * 8192u);
                auto v22 = (v23 + v10);
                auto v21 = float(qkv[v22]);
                v16 = v21;
            }
            auto v25 = v11;
            auto v27 = v16;
            auto v30 = (v10 * 4u);
            auto v29 = (v30 + v12);
            auto v28 = float(conv[v29]);
            auto v26 = (v27 * v28);
            v11 = (v25 + v26);
        }
        auto v13 = float(gdn_silu(half(v11)));
        channels[v6]=half(v13);
        auto v33 = v5;
        auto v35 = (v13 * v13);
        auto v34 = float(half(v35));
        auto v32 = float(half(v33) + half(v34));
        v5 = v32;
        auto v36 = (thread_position_in_grid.y == 0u);
        if (v36) {
            auto v37 = uint(length);
            for (; v37 < 3u; v37 += 1u) {
                auto v41 = (v37 - uint(length));
                auto v40 = (v41 * 8192u);
                auto v39 = (v40 + v10);
                auto v44 = (v37 * 8192u);
                auto v43 = (v44 + v10);
                auto v42 = float(previous[v43]);
                history[v39]=half(v42);
            }
        }
        auto v47 = (thread_position_in_grid.y + 3u);
        auto v46 = (v47 >= uint(length));
        if (v46) {
            auto v51 = (thread_position_in_grid.y + 3u);
            auto v50 = (v51 - uint(length));
            auto v49 = (v50 * 8192u);
            auto v48 = (v49 + v10);
            auto v54 = (thread_position_in_grid.y * 8192u);
            auto v53 = (v54 + v10);
            auto v52 = float(qkv[v53]);
            history[v48]=half(v52);
        }
    }
    v6 = 0u;
    auto v56 = (thread_position_in_grid.z < 32u);
    if (v56) {
        auto v60 = float(simd_sum(half(v5)));
        auto v59 = float(half(v60) + half(as_type<float>(897988541u)));
        auto v58 = precise::rsqrt(v59);
        auto v57 = float(half(v58));
        for (; v6 < 4u; v6 += 1u) {
            auto v65 = (thread_position_in_grid.y * 2048u);
            auto v66 = (v4 % 2048u);
            auto v64 = (v65 + v66);
            auto v62 = (v64 + v6);
            auto v68 = float(channels[v6]);
            auto v67 = (v68 * v57);
            auto v63 = float(half(v67));
            auto v69 = (thread_position_in_grid.z < 16u);
            if (v69) {
                auto v71 = float(half(as_type<float>(1035273459u)));
                auto v70 = (v63 * v71);
                q[v62]=half(v70);
            } else {
                k[v62]=half(v63);
            }
        }
    } else {
        for (; v6 < 4u; v6 += 1u) {
            auto v78 = (thread_position_in_grid.y * 4096u);
            auto v77 = (v78 + v4);
            auto v76 = (v77 - 4096u);
            auto v75 = (v76 + v6);
            auto v79 = float(channels[v6]);
            v[v75]=half(v79);
        }
    }
}
{
if (thread_position_in_grid.z == 0) {
    uint3 pos = thread_position_in_grid;
    auto v11 = (pos.y * 32u);
    auto v2 = (v11 + pos.x);
    auto v3 = float(a[v2] + bias[pos.x]);
    auto v4 = float(exp(-abs(half(v3))));
    auto v5 = (as_type<float>(1065353216u) + v4);
    auto v6 = v4;
    auto v12 = (v5 > as_type<float>(1065353216u));
    if (v12) {
        auto v14 = log(v5);
        auto v15 = (v5 - as_type<float>(1065353216u));
        auto v13 = (v14 / v15);
        v6 = (v4 * v13);
    }
    auto v17 = max(v3, 0.f);
    auto v16 = (v17 + v6);
    auto v7 = float(half(v16));
    auto v22 = float(log_a[pos.x]);
    auto v21 = precise::exp(v22);
    auto v20 = (as_type<float>(3212836864u) * v21);
    auto v19 = (v20 * v7);
    auto v18 = precise::exp(v19);
    decay[v2] = v18;
    auto v8 = float(b[v2]);
    auto v9 = float(1 / (1 + precise::exp(abs(half(v8)))));
    auto v10 = (as_type<float>(1065353216u) - v9);
    auto v24 = (v8 < as_type<float>(0u));
    if (v24) {
        v10 = v9;
    }
    beta[v2] = half(v10);
}
}
}
kernel void prepare(device const half* qkv, device const half* previous, device const half* conv, device const half* log_a, device const half* a, device const half* bias, device const half* b, device half* q, device half* k, device half* v, device half* history, device float* decay, device half* beta, uint3 thread_position_in_grid [[thread_position_in_grid]], uint3 size [[threads_per_threadgroup]]){
uint length=size.y;
{
half channels[4];
    auto v7 = (thread_position_in_grid.z * 128u);
    auto v8 = (thread_position_in_grid.x * 4u);
    auto v4 = (v7 + v8);
    auto v5 = as_type<float>(0u);
    auto v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v10 = (v4 + v6);
        auto v11 = as_type<float>(0u);
        auto v12 = 0u;
        #pragma clang loop unroll(full)
        for (; v12 < 4u; v12 += 1u) {
            auto v15 = (thread_position_in_grid.y + v12);
            auto v16 = as_type<float>(0u);
            auto v17 = (v15 < 3u);
            if (v17) {
                auto v20 = (v15 * 8192u);
                auto v19 = (v20 + v10);
                auto v18 = float(previous[v19]);
                v16 = v18;
            } else {
                auto v24 = (v15 - 3u);
                auto v23 = (v24 * 8192u);
                auto v22 = (v23 + v10);
                auto v21 = float(qkv[v22]);
                v16 = v21;
            }
            auto v25 = v11;
            auto v27 = v16;
            auto v30 = (v10 * 4u);
            auto v29 = (v30 + v12);
            auto v28 = float(conv[v29]);
            auto v26 = (v27 * v28);
            v11 = (v25 + v26);
        }
        auto v13 = float(gdn_silu(half(v11)));
        channels[v6]=half(v13);
        auto v33 = v5;
        auto v35 = (v13 * v13);
        auto v34 = float(half(v35));
        auto v32 = float(half(v33) + half(v34));
        v5 = v32;
        auto v36 = (thread_position_in_grid.y == 0u);
        if (v36) {
            auto v37 = uint(length);
            for (; v37 < 3u; v37 += 1u) {
                auto v41 = (v37 - uint(length));
                auto v40 = (v41 * 8192u);
                auto v39 = (v40 + v10);
                auto v44 = (v37 * 8192u);
                auto v43 = (v44 + v10);
                auto v42 = float(previous[v43]);
                history[v39]=half(v42);
            }
        }
        auto v47 = (thread_position_in_grid.y + 3u);
        auto v46 = (v47 >= uint(length));
        if (v46) {
            auto v51 = (thread_position_in_grid.y + 3u);
            auto v50 = (v51 - uint(length));
            auto v49 = (v50 * 8192u);
            auto v48 = (v49 + v10);
            auto v54 = (thread_position_in_grid.y * 8192u);
            auto v53 = (v54 + v10);
            auto v52 = float(qkv[v53]);
            history[v48]=half(v52);
        }
    }
    v6 = 0u;
    auto v56 = (thread_position_in_grid.z < 32u);
    if (v56) {
        auto v60 = float(simd_sum(half(v5)));
        auto v59 = float(half(v60) + half(as_type<float>(897988541u)));
        auto v58 = precise::rsqrt(v59);
        auto v57 = float(half(v58));
        for (; v6 < 4u; v6 += 1u) {
            auto v65 = (thread_position_in_grid.y * 2048u);
            auto v66 = (v4 % 2048u);
            auto v64 = (v65 + v66);
            auto v62 = (v64 + v6);
            auto v68 = float(channels[v6]);
            auto v67 = (v68 * v57);
            auto v63 = float(half(v67));
            auto v69 = (thread_position_in_grid.z < 16u);
            if (v69) {
                auto v71 = float(half(as_type<float>(1035273459u)));
                auto v70 = (v63 * v71);
                q[v62]=half(v70);
            } else {
                k[v62]=half(v63);
            }
        }
    } else {
        for (; v6 < 4u; v6 += 1u) {
            auto v78 = (thread_position_in_grid.y * 4096u);
            auto v77 = (v78 + v4);
            auto v76 = (v77 - 4096u);
            auto v75 = (v76 + v6);
            auto v79 = float(channels[v6]);
            v[v75]=half(v79);
        }
    }
}
{
if (thread_position_in_grid.z == 0) {
    uint3 pos = thread_position_in_grid;
    auto v11 = (pos.y * 32u);
    auto v2 = (v11 + pos.x);
    auto v3 = float(a[v2] + bias[pos.x]);
    auto v4 = float(exp(-abs(half(v3))));
    auto v5 = (as_type<float>(1065353216u) + v4);
    auto v6 = v4;
    auto v12 = (v5 > as_type<float>(1065353216u));
    if (v12) {
        auto v14 = log(v5);
        auto v15 = (v5 - as_type<float>(1065353216u));
        auto v13 = (v14 / v15);
        v6 = (v4 * v13);
    }
    auto v17 = max(v3, 0.f);
    auto v16 = (v17 + v6);
    auto v7 = float(half(v16));
    auto v22 = float(log_a[pos.x]);
    auto v21 = precise::exp(v22);
    auto v20 = (as_type<float>(3212836864u) * v21);
    auto v19 = (v20 * v7);
    auto v18 = precise::exp(v19);
    decay[v2] = v18;
    auto v8 = float(b[v2]);
    auto v9 = float(1 / (1 + precise::exp(abs(half(v8)))));
    auto v10 = (as_type<float>(1065353216u) - v9);
    auto v24 = (v8 < as_type<float>(0u));
    if (v24) {
        v10 = v9;
    }
    beta[v2] = half(v10);
}
}
}
)msl");
    return lib;
}
inline Dispatch normalized_embedding(){
    static auto pipeline=library().pipeline("normalized_embedding");
    return {pipeline,{1,1,1},{512,1,1},{in(0),out(0)}};
}
inline Dispatch label_probabilities(){
    static auto pipeline=library().pipeline("label_probabilities");
    return {pipeline,{1,1,1},{32,1,1},{in(0),in(1),in(2),out(0)}};
}
inline Dispatch expand_ple(size_t rows){
    static auto pipeline=library().pipeline("expand_ple");
    return {pipeline,{rows*8,1,1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}};
}
inline Dispatch hc_activate(size_t rows){
    static auto pipeline=library().pipeline("hc_activate");
    return {pipeline,{rows,1,1},{256,1,1},{in(0),out(0)}};
}
inline Dispatch hc_mix(size_t rows){
    static auto pipeline=library().pipeline("hc_mix");
    return {pipeline,{8,rows,1},{256,1,1},{in(0),in(1),in(2),out(0),out(1)}};
}
inline Dispatch hc_final(size_t rows){
    static auto pipeline=library().pipeline("hc_final");
    return {pipeline,{8,rows,1},{256,1,1},{in(0),in(1),out(0)}};
}
inline Dispatch hc_residual(size_t rows){
    static auto pipeline=library().pipeline("hc_residual");
    return {pipeline,{rows*32,1,1},{256,1,1},{in(0),in(1),in(2),out(0)}};
}
inline Dispatch hc_chunk(size_t rows, Binding part, Binding offset){
    static auto pipeline=library().pipeline("hc_chunk");
    return {pipeline,{rows*32,1,1},{256,1,1},{in(0),part,in(1),offset,out(0)}};
}
inline Dispatch hc_group(size_t rows, Binding input, Binding scale, Binding output){
    static auto pipeline=library().pipeline("hc_group");
    return {pipeline,{rows*4,1,1},{512,1,1},{input,scale,output}};
}
inline Dispatch hc_group_float(size_t rows){
    static auto pipeline=library().pipeline("hc_group_float");
    return {pipeline,{rows*4,1,1},{512,1,1},{in(0),in(1),out(0)}};
}
inline Dispatch ple_gate(size_t rows){
    static auto pipeline=library().pipeline("ple_gate");
    return {pipeline,{4,rows,1},{512,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}};
}
inline Dispatch ple_temporal(size_t rows, Binding normalized){
    static auto pipeline=library().pipeline("ple_temporal");
    return {pipeline,{32,rows,1},{256,1,1},{in(0),in(1),normalized,in(3),in(4),out(0),out(1)}};
}
inline Dispatch draft_norm(size_t rows, size_t lanes, Binding input, Binding layout){
    static auto pipeline=library().pipeline("draft_norm");
    return {pipeline,{rows,1,1},{lanes,1,1},{input,in(0),layout,out(0)}};
}
inline Dispatch draft_norm_float(size_t rows, size_t lanes, Binding input, Binding layout){
    static auto pipeline=library().pipeline("draft_norm_float");
    return {pipeline,{rows,1,1},{lanes,1,1},{input,in(0),layout,out(0)}};
}
inline Dispatch draft_add(size_t rows){
    static auto pipeline=library().pipeline("draft_add");
    return {pipeline,{rows*32,1,1},{256,1,1},{in(0),in(1),out(0)}};
}
inline Dispatch route_permutation(){
    static auto pipeline=library().pipeline("route_permutation");
    return {pipeline,{1,1,1},{256,1,1},{in(0),in(1),out(0),out(1),out(2)}};
}
inline Dispatch route_blocks(){
    static auto pipeline=library().pipeline("route_blocks");
    return {pipeline,{1,1,1},{256,1,1},{in(0),in(1),out(0),out(1),out(2),out(3)}};
}
inline Dispatch prepare_prompt(size_t rows){
    static auto pipeline=library().pipeline("prepare_prompt");
    return {pipeline,{1,(rows+7)/8,64},{32,8,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),in(7),out(0),out(1),out(2),out(3),out(4),out(5)}};
}
inline Dispatch prepare(size_t rows, Binding key, Binding decay){
    static auto pipeline=library().pipeline("prepare");
    return {pipeline,{1,1,64},{32,rows,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),tmp(0),key,tmp(2),out(0),decay,tmp(5)}};
}
}
