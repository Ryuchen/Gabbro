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
inline Dispatch prepare_prompt(size_t rows){
    static auto pipeline=library().pipeline("prepare_prompt");
    return {pipeline,{1,(rows+7)/8,64},{32,8,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),in(7),out(0),out(1),out(2),out(3),out(4),out(5)}};
}
inline Dispatch prepare(size_t rows, Binding key, Binding decay){
    static auto pipeline=library().pipeline("prepare");
    return {pipeline,{1,1,64},{32,rows,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),tmp(0),key,tmp(2),out(0),decay,tmp(5)}};
}
}
