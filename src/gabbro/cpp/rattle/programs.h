#pragma once
#include "../gdn_gate.h"
#include "../gdn_update.h"
#include "../accepted_history.h"
#include "../prompt_delta.h"
#include "../rotate_heads.h"
#include "../gate_heads.h"
#include "../kv_pack.h"
#include "../select_eight.h"
#include "../top_token.h"
namespace native::program {
inline constexpr char activation[] = R"msl(
#include <metal_stdlib>
using namespace metal;
inline half hc_gate(half x){
    auto v1 = float(x);
    auto v6 = abs(v1);
    auto v5 = precise::exp(v6);
    auto v4 = (as_type<float>(1065353216u) + v5);
    auto v2 = (as_type<float>(1065353216u) / v4);
    auto v3 = (as_type<float>(1065353216u) - v2);
    auto v7 = (v1 < as_type<float>(0u));
    if (v7) {
        v3 = v2;
    }
    auto v0 = v3;
    return v0;
}
inline half gdn_silu(half x){
    auto v1 = x;
    auto v2 = hc_gate(v1);
    auto v0 = (v1 * v2);
    return v0;
}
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
#include <metal_simdgroup_matrix>
using namespace metal;
inline half hc_gate(half x){
    auto v1 = float(x);
    auto v6 = abs(v1);
    auto v5 = precise::exp(v6);
    auto v4 = (as_type<float>(1065353216u) + v5);
    auto v2 = (as_type<float>(1065353216u) / v4);
    auto v3 = (as_type<float>(1065353216u) - v2);
    auto v7 = (v1 < as_type<float>(0u));
    if (v7) {
        v3 = v2;
    }
    auto v0 = v3;
    return v0;
}
inline half gdn_silu(half x){
    auto v1 = x;
    auto v2 = hc_gate(v1);
    auto v0 = (v1 * v2);
    return v0;
}
template<typename U> inline U gabbro_mlx_sigmoid(U x){
    auto v1 = x;
    auto v2 = U(1);
    auto v7 = abs(v1);
    auto v6 = precise::exp(v7);
    auto v5 = (v2 + v6);
    auto v3 = (v2 / v5);
    auto v4 = (v2 - v3);
    auto v8 = (v1 < as_type<float>(0u));
    if (v8) {
        v4 = v3;
    }
    auto v0 = v4;
    return v0;
}
inline half ple_activation(half dot,half divisor){
    auto v3 = dot;
    auto v4 = divisor;
    auto v1 = (v3 / v4);
    auto v6 = abs(v1);
    auto v7 = half(as_type<float>(897988541u));
    auto v5 = max(v6,v7);
    auto v2 = precise::sqrt(v5);
    auto v10 = sign(v1);
    auto v9 = (v10 * v2);
    auto v8 = half(v9);
    auto v0 = gabbro_mlx_sigmoid(v8);
    return v0;
}
inline half ple_silu(half x){
    auto v1 = x;
    auto v2 = gabbro_mlx_sigmoid(v1);
    auto v0 = (v2 * v1);
    return v0;
}
kernel void dmtp_conv(device const half* x, device const half* kernel_base, device const half* dyn, device const uint2& layout, device half* out, uint i [[thread_position_in_grid]]){

    auto v3 = (i % 2048u);
    auto v7 = (layout.x * 4096u);
    auto v4 = (v7 + v3);
    auto v10 = (i / 2048u);
    auto v9 = (v10 * 512u);
    auto v11 = (layout.x * 256u);
    auto v8 = (v9 + v11);
    auto v12 = (v3 / 16u);
    auto v5 = (v8 + v12);
    auto v14 = float(kernel_base[v4]);
    auto v15 = float(dyn[v5]);
    auto v13 = (v14 + v15);
    auto v16 = float(x[i]);
    auto v6 = (v13 * v16);
    auto v17 = (i >= 2048u);
    if (v17) {
        auto v18 = v6;
        auto v22 = (v4 + 2048u);
        auto v21 = float(kernel_base[v22]);
        auto v24 = (v5 + 128u);
        auto v23 = float(dyn[v24]);
        auto v20 = (v21 + v23);
        auto v26 = (i - 2048u);
        auto v25 = float(x[v26]);
        auto v19 = (v20 * v25);
        v6 = (v18 + v19);
    }
    auto v28 = (layout.x * layout.y);
    auto v27 = (v28 == 1u);
    if (v27) {
        auto v29 = clamp(v6, -1000.0f, 1000.0f);
        v6 = v29;
    }
    out[i]=half(v6);
}
kernel void dmtp_rope(device const half* x, device const half* gamma, device const uint2& layout, device half* out, uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]){

    auto v15 = (group.y * layout.y);
    auto v14 = (v15 + group.x);
    auto v5 = (v14 * 256u);
    auto v6 = 0u;
    auto v16 = (layout.y != 16u);
    if (v16) {
        auto v19 = (group.y * layout.y);
        auto v18 = (v19 * 512u);
        auto v21 = (group.x / 2u);
        auto v20 = (v21 * 1024u);
        auto v17 = (v18 + v20);
        auto v23 = (group.x % 2u);
        auto v22 = (v23 * 256u);
        v5 = (v17 + v22);
        auto v24 = (group.x / 2u);
        v6 = (v24 * 256u);
    }
    auto v7 = as_type<float>(0u);
    auto v8 = tid;
    for (; v8 < 256u; v8 += 32u) {
        auto v27 = (v5 + v8);
        auto v26 = float(x[v27]);
        auto v28 = v7;
        auto v29 = (v26 * v26);
        v7 = (v28 + v29);
        auto v30 = (layout.y != 16u);
        if (v30) {
            auto v32 = (v5 + 512u);
            auto v31 = (v32 + v8);
            auto v35 = (v5 + 512u);
            auto v34 = (v35 + v8);
            auto v33 = float(x[v34]);
            out[v31]=half(v33);
        }
    }
    auto v39 = simd_sum(v7);
    auto v38 = (v39 / as_type<float>(1132462080u));
    auto v37 = (v38 + as_type<float>(897988541u));
    auto v9 = precise::rsqrt(v37);
    auto v42 = (v5 + tid);
    auto v41 = float(x[v42]);
    auto v40 = (v41 * v9);
    auto v45 = (v6 + tid);
    auto v44 = float(gamma[v45]);
    auto v43 = (as_type<float>(1065353216u) + v44);
    auto v10 = (v40 * v43);
    auto v49 = (v5 + 32u);
    auto v48 = (v49 + tid);
    auto v47 = float(x[v48]);
    auto v46 = (v47 * v9);
    auto v53 = (v6 + 32u);
    auto v52 = (v53 + tid);
    auto v51 = float(gamma[v52]);
    auto v50 = (as_type<float>(1065353216u) + v51);
    auto v11 = (v46 * v50);
    auto v54 = (layout.x + group.y);
    auto v12 = precise::cos(float(v54) * precise::pow(1.0e7f, -float(tid) / 32.0f));
    auto v55 = (layout.x + group.y);
    auto v13 = precise::sin(float(v55) * precise::pow(1.0e7f, -float(tid) / 32.0f));
    auto v56 = (v5 + tid);
    auto v58 = (v10 * v12);
    auto v59 = (v11 * v13);
    auto v57 = (v58 - v59);
    out[v56]=half(v57);
    auto v62 = (v5 + 32u);
    auto v61 = (v62 + tid);
    auto v64 = (v10 * v13);
    auto v65 = (v11 * v12);
    auto v63 = (v64 + v65);
    out[v61]=half(v63);
    v8 = (tid + 64u);
    for (; v8 < 256u; v8 += 32u) {
        auto v68 = (v5 + v8);
        auto v72 = (v5 + v8);
        auto v71 = float(x[v72]);
        auto v70 = (v71 * v9);
        auto v75 = (v6 + v8);
        auto v74 = float(gamma[v75]);
        auto v73 = (as_type<float>(1065353216u) + v74);
        auto v69 = (v70 * v73);
        out[v68]=half(v69);
    }
}
kernel void dmtp_attention(device const half* q, device const half* history, device const half* current, device const uint2& layout, device half* out, uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]){
threadgroup float scores[2048],partial[16];
    auto v5 = (tid % 32u);
    auto v6 = (tid / 32u);
    auto v15 = (group.y * 4096u);
    auto v16 = (group.x * 256u);
    auto v7 = (v15 + v16);
    auto v17 = (group.x / 8u);
    auto v8 = (v17 * 256u);
    auto v9 = 4096u;
    auto v10 = (layout.y * 1024u);
    auto v11 = 0u;
    auto v18 = (layout.y == 4u);
    if (v18) {
        v9 = 1024u;
        v10 = 0u;
    } else {
        auto v21 = (layout.x + group.y);
        auto v20 = (v21 + 1u);
        auto v19 = (v20 > 2048u);
        if (v19) {
            auto v23 = (layout.x + group.y);
            auto v22 = (v23 + 1u);
            v11 = (v22 - 2048u);
        }
    }
    auto v12 = -INFINITY;
    auto v13 = as_type<float>(0u);
    auto v14 = as_type<float>(0u);
    while (true) {
        auto v25 = v11;
        auto v26 = (layout.x + 8u);
        auto v24 = (v25 < v26);
        if (v24) {
            auto v27 = (v11 + 2048u);
            auto v36 = v27;
            auto v37 = (layout.x + 8u);
            auto v35 = (v36 > v37);
            if (v35) {
                v27 = (layout.x + 8u);
            }
            auto v28 = v12;
            auto v29 = (v11 + v6);
            for (; v29 < v27; v29 += 16u) {
                auto v41 = (v29 * v9);
                auto v39 = (v41 + v10);
                auto v42 = (v29 >= layout.x);
                if (v42) {
                    auto v43 = (v29 - layout.x);
                    v39 = (v43 * 1024u);
                }
                auto v47 = (v5 * 8u);
                auto v46 = (v7 + v47);
                auto v49 = (v39 + v8);
                auto v50 = (v5 * 8u);
                auto v48 = (v49 + v50);
                auto v52 = (v29 < layout.x);
                auto v45 = (dot(float4(*((device const half4*)(q+v46))),float4(*((device const half4*)((uint(v52)?history:current)+v48)))) + dot(float4(*((device const half4*)(q+v46+4))),float4(*((device const half4*)((uint(v52)?history:current)+v48+4)))));
                auto v44 = simd_sum(v45);
                auto v40 = (v44 * as_type<float>(1031798784u));
                auto v53 = (v5 == 0u);
                if (v53) {
                    auto v54 = (v29 - v11);
                    scores[v54]=v40;
                }
                auto v56 = max(v28,v40);
                v28 = v56;
            }
            auto v57 = (v5 == 0u);
            if (v57) {
                partial[v6]=v28;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v61 = (v5 % 16u);
            auto v60 = float(partial[v61]);
            auto v30 = simd_max(v60);
            auto v62 = (v12 - v30);
            auto v31 = metal::fast::exp(v62);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v32 = as_type<float>(0u);
            v29 = tid;
            while (true) {
                auto v65 = v29;
                auto v66 = (v27 - v11);
                auto v64 = (v65 < v66);
                if (v64) {
                    auto v69 = float(scores[v29]);
                    auto v68 = (v69 - v30);
                    auto v67 = metal::fast::exp(v68);
                    scores[v29]=v67;
                    v32 = (v32 + v67);
                    v29 = (v29 + 512u);
                } else {
                    break;
                }
            }
            auto v33 = simd_sum(v32);
            auto v71 = (v5 == 0u);
            if (v71) {
                partial[v6]=v33;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v34 = as_type<float>(0u);
            auto v74 = (v5 < 16u);
            if (v74) {
                auto v75 = float(partial[v5]);
                v34 = v75;
            }
            auto v76 = (v13 * v31);
            auto v77 = simd_sum(v34);
            v13 = (v76 + v77);
            v12 = v30;
            v14 = (v14 * v31);
            auto v78 = v11;
            auto v79 = (tid / 256u);
            v29 = (v78 + v79);
            for (; v29 < v27; v29 += 2u) {
                auto v82 = (v29 * v9);
                auto v81 = (v82 + v10);
                auto v83 = (v29 >= layout.x);
                if (v83) {
                    auto v84 = (v29 - layout.x);
                    v81 = (v84 * 1024u);
                }
                auto v85 = v14;
                auto v88 = (v29 - v11);
                auto v87 = float(scores[v88]);
                auto v92 = (v81 + v8);
                auto v91 = (v92 + 512u);
                auto v93 = (tid % 256u);
                auto v90 = (v91 + v93);
                auto v95 = (v29 < layout.x);
                auto v89 = float((uint(v95)?history:current)[v90]);
                auto v86 = (v87 * v89);
                v14 = (v85 + v86);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v97 = v27;
            v11 = v97;
        } else {
            break;
        }
    }
    scores[tid]=v14;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v100 = (tid < 256u);
    if (v100) {
        auto v101 = (v7 + tid);
        auto v104 = float(scores[tid]);
        auto v106 = (tid + 256u);
        auto v105 = float(scores[v106]);
        auto v103 = (v104 + v105);
        auto v102 = (v103 / v13);
        out[v101]=half(v102);
    }
}
kernel void dmtp_history(device const half* old, device const half* fresh, device const uint4& layout, device half* out, uint i [[thread_position_in_grid]]){

    auto v5 = (layout.x * layout.y);
    auto v4 = (i < v5);
    if (v4) {
        auto v6 = float(old[i]);
        out[i]=half(v6);
    } else {
        auto v11 = (i / layout.y);
        auto v10 = (v11 - layout.x);
        auto v8 = (v10 + layout.z);
        auto v9 = 0u;
        auto v12 = (layout.y == 1024u);
        if (v12) {
            v9 = 4096u;
        }
        auto v16 = (v8 * 5120u);
        auto v15 = (v16 + v9);
        auto v17 = (i % layout.y);
        auto v14 = (v15 + v17);
        auto v13 = float(fresh[v14]);
        out[i]=half(v13);
    }
}
kernel void dmtp_input(device const half* a, device const half* b, device half* out, uint i [[thread_position_in_grid]]){

    auto v1 = (i / 8192u);
    auto v2 = (i % 2048u);
    auto v5 = (v1 * 2048u);
    auto v4 = (v5 + v2);
    auto v3 = float(a[v4]);
    auto v6 = (v1 == 1u);
    if (v6) {
        auto v7 = v3;
        auto v8 = float(b[v2]);
        v3 = (v7 + v8);
    }
    out[i]=half(v3);
}
kernel void dmtp_gate(device const half* a, device const half* b, device half* out, uint i [[thread_position_in_grid]]){

    auto v2 = float(a[i]);
    auto v6 = float(b[i]);
    auto v5 = (as_type<float>(0u) - v6);
    auto v4 = metal::fast::exp(v5);
    auto v3 = (as_type<float>(1065353216u) + v4);
    auto v1 = (v2 / v3);
    out[i]=half(v1);
}
kernel void flash_capture(device const half* a, device const half* b, device const half* c, device const half* d, device const half* e, device half* out, uint i [[thread_position_in_grid]]){

    auto v3 = (i / 2048u);
    auto v2 = (v3 % 5u);
    auto v6 = (i / 10240u);
    auto v5 = (v6 * 2048u);
    auto v7 = (i % 2048u);
    auto v4 = (v5 + v7);
    auto v1 = float((v2==0?a:v2==1?b:v2==2?c:v2==3?d:e)[v4]);
    out[i]=half(v1);
}
kernel void flash_history(device const half* old, device const half* fresh, device const uint& retained, device half* out, uint i [[thread_position_in_grid]]){

    auto v3 = (uint(retained) * 2560u);
    auto v2 = (i < v3);
    if (v2) {
        auto v4 = float(old[i]);
        out[i]=half(v4);
    } else {
        auto v8 = (uint(retained) * 2560u);
        auto v7 = (i - v8);
        auto v6 = float(fresh[v7]);
        out[i]=half(v6);
    }
}
kernel void flash_conv(device const half* x, device const half* kernel_base, device const half* dyn, device const float* residual, device const uint& side, device float* out, uint i [[thread_position_in_grid]]){

    auto v2 = (i % 2048u);
    auto v6 = (uint(side) * 4096u);
    auto v3 = (v6 + v2);
    auto v9 = (i / 2048u);
    auto v8 = (v9 * 512u);
    auto v10 = (uint(side) * 256u);
    auto v7 = (v8 + v10);
    auto v11 = (v2 / 16u);
    auto v4 = (v7 + v11);
    auto v13 = float(kernel_base[v3]);
    auto v14 = float(dyn[v4]);
    auto v12 = (v13 + v14);
    auto v15 = float(x[i]);
    auto v5 = (v12 * v15);
    auto v16 = (i >= 2048u);
    if (v16) {
        auto v17 = v5;
        auto v21 = (v3 + 2048u);
        auto v20 = float(kernel_base[v21]);
        auto v23 = (v4 + 128u);
        auto v22 = float(dyn[v23]);
        auto v19 = (v20 + v22);
        auto v25 = (i - 2048u);
        auto v24 = float(x[v25]);
        auto v18 = (v19 * v24);
        v5 = (v17 + v18);
    }
    auto v26 = (uint(side) == 1u);
    if (v26) {
        auto v27 = v5;
        auto v28 = float(residual[i]);
        v5 = (v27 + v28);
    }
    out[i]=v5;
}
kernel void flash_rope(device const half* x, device const half* gamma, device const uint2& layout, device half* out, uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]){

    auto v11 = (group.y * layout.y);
    auto v10 = (v11 + group.x);
    auto v5 = (v10 * 128u);
    auto v6 = 0u;
    auto v12 = (layout.y != 16u);
    if (v12) {
        auto v15 = (group.y * layout.y);
        auto v14 = (v15 * 256u);
        auto v17 = (group.x / 2u);
        auto v16 = (v17 * 512u);
        auto v13 = (v14 + v16);
        auto v19 = (group.x % 2u);
        auto v18 = (v19 * 128u);
        v5 = (v13 + v18);
        auto v20 = (group.x / 2u);
        v6 = (v20 * 128u);
    }
    auto v7 = as_type<float>(0u);
    auto v8 = tid;
    for (; v8 < 128u; v8 += 32u) {
        auto v23 = (v5 + v8);
        auto v22 = float(x[v23]);
        auto v24 = v7;
        auto v25 = (v22 * v22);
        v7 = (v24 + v25);
        auto v26 = (layout.y != 16u);
        if (v26) {
            auto v28 = (v5 + 256u);
            auto v27 = (v28 + v8);
            auto v31 = (v5 + 256u);
            auto v30 = (v31 + v8);
            auto v29 = float(x[v30]);
            out[v27]=half(v29);
        }
    }
    auto v35 = simd_sum(v7);
    auto v34 = (v35 / as_type<float>(1124073472u));
    auto v33 = (v34 + as_type<float>(897988541u));
    auto v9 = precise::rsqrt(v33);
    v8 = tid;
    for (; v8 < 64u; v8 += 32u) {
        auto v43 = (v5 + v8);
        auto v42 = float(x[v43]);
        auto v41 = (v42 * v9);
        auto v45 = (v6 + v8);
        auto v44 = float(gamma[v45]);
        auto v37 = (v41 * v44);
        auto v49 = (v5 + 64u);
        auto v48 = (v49 + v8);
        auto v47 = float(x[v48]);
        auto v46 = (v47 * v9);
        auto v52 = (v6 + 64u);
        auto v51 = (v52 + v8);
        auto v50 = float(gamma[v51]);
        auto v38 = (v46 * v50);
        auto v53 = (layout.x + group.y);
        auto v39 = precise::cos(float(v53) * precise::pow(1.0e7f, -float(v8) / 64.0f));
        auto v54 = (layout.x + group.y);
        auto v40 = precise::sin(float(v54) * precise::pow(1.0e7f, -float(v8) / 64.0f));
        auto v55 = (v5 + v8);
        auto v57 = (v37 * v39);
        auto v58 = (v38 * v40);
        auto v56 = (v57 - v58);
        out[v55]=half(v56);
        auto v61 = (v5 + 64u);
        auto v60 = (v61 + v8);
        auto v63 = (v37 * v40);
        auto v64 = (v38 * v39);
        auto v62 = (v63 + v64);
        out[v60]=half(v62);
    }
}
kernel void flash_attention(device const half* q, device const half* history, device const half* current, device const uint2& layout, device half* out, uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]){
threadgroup float scores[2048],partial[16];
    auto v5 = (tid % 32u);
    auto v6 = (tid / 32u);
    auto v19 = (layout.x + group.y);
    auto v7 = (v19 + 1u);
    auto v8 = 0u;
    auto v20 = (v7 > 2048u);
    if (v20) {
        v8 = (v7 - 2048u);
    }
    auto v21 = (group.y * 2048u);
    auto v22 = (group.x * 128u);
    auto v9 = (v21 + v22);
    auto v23 = (group.x / 8u);
    auto v10 = (v23 * 128u);
    auto v11 = (v8 + v6);
    auto v12 = -INFINITY;
    for (; v11 < v7; v11 += 16u) {
        auto v27 = (v11 * 2560u);
        auto v28 = (layout.y * 512u);
        auto v25 = (v27 + v28);
        auto v29 = (v11 >= layout.x);
        if (v29) {
            auto v30 = (v11 - layout.x);
            v25 = (v30 * 512u);
        }
        auto v34 = (v5 * 4u);
        auto v33 = (v9 + v34);
        auto v36 = (v25 + v10);
        auto v37 = (v5 * 4u);
        auto v35 = (v36 + v37);
        auto v39 = (v11 < layout.x);
        auto v32 = dot(float4(*((device const half4*)(q+v33))),float4(*((device const half4*)((uint(v39)?history:current)+v35))));
        auto v31 = simd_sum(v32);
        auto v26 = (v31 * as_type<float>(1035273459u));
        auto v40 = (v5 == 0u);
        if (v40) {
            auto v41 = (v11 - v8);
            scores[v41]=v26;
        }
        auto v43 = max(v12,v26);
        v12 = v43;
    }
    auto v44 = (v5 == 0u);
    if (v44) {
        partial[v6]=v12;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v48 = (v5 % 16u);
    auto v47 = float(partial[v48]);
    auto v13 = simd_max(v47);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v14 = as_type<float>(0u);
    v11 = tid;
    while (true) {
        auto v51 = v11;
        auto v52 = (v7 - v8);
        auto v50 = (v51 < v52);
        if (v50) {
            auto v55 = float(scores[v11]);
            auto v54 = (v55 - v13);
            auto v53 = metal::fast::exp(v54);
            scores[v11]=v53;
            v14 = (v14 + v53);
            v11 = (v11 + 512u);
        } else {
            break;
        }
    }
    auto v15 = simd_sum(v14);
    auto v57 = (v5 == 0u);
    if (v57) {
        partial[v6]=v15;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v16 = as_type<float>(0u);
    auto v60 = (v5 < 16u);
    if (v60) {
        auto v61 = float(partial[v5]);
        v16 = v61;
    }
    auto v17 = simd_sum(v16);
    auto v18 = as_type<float>(0u);
    auto v62 = v8;
    auto v63 = (tid / 128u);
    v11 = (v62 + v63);
    for (; v11 < v7; v11 += 4u) {
        auto v66 = (v11 * 2560u);
        auto v67 = (layout.y * 512u);
        auto v65 = (v66 + v67);
        auto v68 = (v11 >= layout.x);
        if (v68) {
            auto v69 = (v11 - layout.x);
            v65 = (v69 * 512u);
        }
        auto v70 = v18;
        auto v73 = (v11 - v8);
        auto v72 = float(scores[v73]);
        auto v77 = (v65 + v10);
        auto v76 = (v77 + 256u);
        auto v78 = (tid % 128u);
        auto v75 = (v76 + v78);
        auto v80 = (v11 < layout.x);
        auto v74 = float((uint(v80)?history:current)[v75]);
        auto v71 = (v72 * v74);
        v18 = (v70 + v71);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    scores[tid]=v18;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v84 = (tid < 128u);
    if (v84) {
        auto v88 = float(scores[tid]);
        auto v90 = (tid + 128u);
        auto v89 = float(scores[v90]);
        auto v87 = (v88 + v89);
        auto v92 = (tid + 256u);
        auto v91 = float(scores[v92]);
        auto v86 = (v87 + v91);
        auto v94 = (tid + 384u);
        auto v93 = float(scores[v94]);
        auto v85 = (v86 + v93);
        auto v95 = (v9 + tid);
        auto v96 = (v85 / v17);
        out[v95]=half(v96);
    }
}
kernel void flash_local(device const half* scores, device const uint& count, device half* candidates, device uint* ids, uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]]){
constexpr uint take=16,tile=4096; uint capacity=248320*4,start=uint(count)*4-group.y-1;
#define SCORE_BITS(x) (as_type<uint>(float(x)) ^ (float(x)<0.0f ? 0xffffffffu : 0x80000000u))
uint row=group.y,tx=group.x,tiles=grid.x;
constexpr uint local_pass=1,merge_pass=0;
auto base=scores;
#define EMIT(slot,id) {candidates[dst+(slot)]=base[id];ids[dst+(slot)]=first+(id);}
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void flash_merge(device const half* candidates, device const uint* ids, device const uint& count, device uint* selected, uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]]){
constexpr uint take=16,tile=4096; uint capacity=uint(count)*4,start=uint(count)*4-group.y-1;
#define SCORE_BITS(x) (as_type<uint>(float(x)) ^ (float(x)<0.0f ? 0xffffffffu : 0x80000000u))
uint row=group.y; constexpr uint tx=0,tiles=1,local_pass=0,merge_pass=1;
auto base=candidates;
#define EMIT(slot,id) selected[dst+(slot)]=ids[first+(id)]
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void flash_select(device const half* logits, device const uint* candidates, device const int* selection, device const half* edge, device const half* prev, device const half* next, device const uint2& layout, device int* out, uint t [[thread_index_in_threadgroup]]){
threadgroup uint tokens[16]; threadgroup float values[16];
    auto v3 = (t % 32u);
    auto v4 = (t / 32u);
    auto v5 = layout.x;
    auto v6 = 0u;
    for (; v6 < layout.y; v6 += 1u) {
        auto v16 = (v6 * 16u);
        auto v15 = (v16 + v4);
        auto v8 = candidates[v15];
        auto v9 = v8;
        auto v10 = uint(selection[0u]);
        auto v17 = (v8 >= v10);
        if (v17) {
            auto v20 = (2u + v8);
            auto v19 = (v20 - v10);
            auto v18 = uint(selection[v19]);
            v9 = v18;
        }
        auto v11 = as_type<float>(0u);
        auto v12 = v3;
        for (; v12 < 256u; v12 += 32u) {
            auto v22 = v11;
            auto v27 = (v6 * 256u);
            auto v26 = (v27 + v12);
            auto v25 = float(edge[v26]);
            auto v30 = (v5 * 256u);
            auto v29 = (v30 + v12);
            auto v28 = float(prev[v29]);
            auto v24 = (v25 * v28);
            auto v33 = (v9 * 256u);
            auto v32 = (v33 + v12);
            auto v31 = float(next[v32]);
            auto v23 = (v24 * v31);
            v11 = (v22 + v23);
        }
        auto v13 = simd_sum(v11);
        auto v34 = (v3 == 0u);
        if (v34) {
            auto v35 = v9;
            auto v39 = (v6 * 248320u);
            auto v38 = (v39 + v8);
            auto v37 = float(logits[v38]);
            auto v36 = (v13 + v37);
            tokens[v4]=v35,values[v4]=v36;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v14 = 0u;
        v12 = 1u;
        for (; v12 < 16u; v12 += 1u) {
            auto v44 = float(values[v12]);
            auto v45 = float(values[v14]);
            auto v43 = (v44 > v45);
            if (v43) {
                auto v46 = v12;
                v14 = v46;
            } else {
                auto v48 = float(values[v12]);
                auto v49 = float(values[v14]);
                auto v47 = (v48 == v49);
                if (v47) {
                    auto v51 = tokens[v12];
                    auto v52 = tokens[v14];
                    auto v50 = (v51 < v52);
                    if (v50) {
                        auto v53 = v12;
                        v14 = v53;
                    }
                }
            }
        }
        auto v54 = tokens[v14];
        v5 = v54;
        auto v55 = (t == 0u);
        if (v55) {
            out[v6]=int(v5);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void ane_scale(device const half* x, device const float& limit, device const uint& width, device float* scales, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
threadgroup float partial[16];
    auto v3 = as_type<float>(0u);
    auto v4 = 0u;
    for (; v4 < uint(width); v4 += 2048u) {
        auto v7 = 0u;
        #pragma clang loop unroll(full)
        for (; v7 < 4u; v7 += 1u) {
            auto v13 = (row * uint(width));
            auto v12 = (v13 + v4);
            auto v14 = (4u * lane);
            auto v11 = (v12 + v14);
            auto v10 = (v11 + v7);
            auto v9 = float(x[v10]);
            auto v15 = v3;
            auto v16 = (v9 * v9);
            v3 = (v15 + v16);
        }
    }
    auto v5 = simd_sum(v3);
    auto v18 = (lane % 32u);
    auto v17 = (v18 == 0u);
    if (v17) {
        auto v19 = (lane / 32u);
        partial[v19]=v5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v22 = (lane < 32u);
    if (v22) {
        auto v23 = as_type<float>(0u);
        auto v25 = (lane < 16u);
        if (v25) {
            auto v26 = partial[lane];
            v23 = v26;
        }
        auto v24 = simd_sum(v23);
        auto v27 = (lane == 0u);
        if (v27) {
            auto v29 = limit;
            auto v31 = precise::sqrt(v24);
            auto v30 = max(v31,as_type<float>(841731191u));
            auto v28 = (v29 / v30);
            auto v35 = precise::log2(v28);
            auto v34 = floor(v35);
            auto v36 = (as_type<float>(0u) - as_type<float>(1103101952u));
            auto v33 = clamp(v34,v36,as_type<float>(1097859072u));
            auto v32 = exp2(v33);
            scales[row]=v32;
        }
    }
}
kernel void normalized_embedding(device const half* x, device float* y, uint t [[thread_index_in_threadgroup]]){
threadgroup float partial[16]; float4 values;
    auto v4 = (t * 4u);
    values=float4(*(device const half4*)(x+v4));
    auto v1 = as_type<float>(0u);
    auto v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 4u; v2 += 1u) {
        auto v7 = float(values[v2]);
        auto v8 = v1;
        auto v9 = (v7 * v7);
        v1 = (v8 + v9);
    }
    auto v3 = simd_sum(v1);
    auto v11 = (t % 32u);
    auto v10 = (v11 == 0u);
    if (v10) {
        auto v12 = (t / 32u);
        partial[v12]=float(v3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = (t < 32u);
    if (v15) {
        auto v16 = as_type<float>(0u);
        auto v18 = (t < 16u);
        if (v18) {
            auto v19 = float(partial[t]);
            v16 = v19;
        }
        auto v17 = simd_sum(v16);
        auto v20 = (t == 0u);
        if (v20) {
            auto v22 = (v17 + as_type<float>(730643660u));
            auto v21 = precise::rsqrt(v22);
            partial[0u]=float(v21);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v25 = (t * 4u);
    auto v27 = values;
    auto v28 = float(partial[0u]);
    auto v26 = (v27 * v28);
    *(device float4*)(y+v25)=v26;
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
        auto v21 = metal::fast::exp(v22);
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

    auto v6 = (i / 2u);
    auto v5 = uint(data[v6]);
    auto v8 = (i % 2u);
    auto v7 = (v8 * 4u);
    auto v4 = (v5 >> v7);
    auto v1 = (v4 & 15u);
    auto v2 = (i / 32u);
    auto v10 = float(scales[v2]);
    auto v11 = float(v1);
    auto v12 = float(biases[v2]);
    auto v9 = metal::fma(v10, v11, v12);
    auto v3 = float(bfloat(v9));
    auto v14 = half(v3);
    auto v15 = multiplier[0];
    auto v13 = (v14 * v15);
    y[i]=half(v13);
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
constexpr uint first=0;

    auto v5 = (first * 8192u);
    auto v2 = (v5 + thread_position_in_grid.x);
    auto v7 = (thread_position_in_grid.x / 8192u);
    auto v6 = (v7 * 2048u);
    auto v8 = (thread_position_in_grid.x % 2048u);
    auto v3 = (v6 + v8);
    auto v10 = float(branch[v3]);
    auto v12 = (v2 / 2048u);
    auto v11 = float(scale[v12]);
    auto v9 = (v10 * v11);
    auto v4 = float(half(v9));
    auto v14 = float(h[v2]);
    auto v13 = (v14 + v4);
    out[v2]=half(v13);
}
kernel void hc_chunk(device const half* h, device const half* branch, device const half* scale, device const uint& start, device half* out, uint3 thread_position_in_grid [[thread_position_in_grid]]){
uint first=start;

    auto v5 = (first * 8192u);
    auto v2 = (v5 + thread_position_in_grid.x);
    auto v7 = (thread_position_in_grid.x / 8192u);
    auto v6 = (v7 * 2048u);
    auto v8 = (thread_position_in_grid.x % 2048u);
    auto v3 = (v6 + v8);
    auto v10 = float(branch[v3]);
    auto v12 = (v2 / 2048u);
    auto v11 = float(scale[v12]);
    auto v9 = (v10 * v11);
    auto v4 = float(half(v9));
    auto v14 = float(h[v2]);
    auto v13 = (v14 + v4);
    out[v2]=half(v13);
}
kernel void hc_group(device const half* x, device const float* scale, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
constexpr uint width=0,grouped=1,first=0;
threadgroup float partial[32];
    auto v6 = width;
    auto v7 = 0u;
    auto v14 = (grouped == 1u);
    if (v14) {
        v6 = 2048u;
        auto v15 = (row % 4u);
        v7 = (v15 * v6);
    }
    auto v8 = (first + row);
    auto v9 = as_type<float>(0u);
    auto v10 = (lane * 4u);
    while (v10 < v6) {
        auto v17 = 0u;
        #pragma clang loop unroll(full)
        for (; v17 < 4u; v17 += 1u) {
            auto v22 = (row * v6);
            auto v21 = (v22 + v10);
            auto v20 = (v21 + v17);
            auto v19 = float(x[v20]);
            auto v23 = metal::fma(v19, v19, v9);
            v9 = v23;
        }
        auto v24 = v10;
        auto v25 = (threads * 4u);
        v10 = (v24 + v25);
    }
    auto v11 = simd_sum(v9);
    auto v27 = (lane % 32u);
    auto v26 = (v27 == 0u);
    if (v26) {
        auto v28 = (lane / 32u);
        partial[v28]=float(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v31 = (lane < 32u);
    if (v31) {
        auto v32 = as_type<float>(0u);
        auto v35 = (threads / 32u);
        auto v34 = (lane < v35);
        if (v34) {
            auto v36 = float(partial[lane]);
            v32 = v36;
        }
        auto v33 = simd_sum(v32);
        auto v37 = (lane == 0u);
        if (v37) {
            auto v41 = float(v6);
            auto v40 = (v33 / v41);
            auto v39 = (v40 + as_type<float>(897988541u));
            auto v38 = precise::rsqrt(v39);
            partial[0u]=float(v38);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v12 = float(partial[0u]);
    auto v13 = lane;
    while (v13 < v6) {
        auto v46 = (v8 * v6);
        auto v45 = (v46 + v13);
        auto v51 = (row * v6);
        auto v50 = (v51 + v13);
        auto v49 = float(x[v50]);
        auto v48 = (v49 * v12);
        auto v53 = (v7 + v13);
        auto v52 = float(scale[v53]);
        auto v47 = (v48 * v52);
        out[v45]=half(v47);
        v13 = (v13 + threads);
    }
}
kernel void hc_group_float(device const float* x, device const float* scale, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
constexpr uint width=0,grouped=1,first=0;
threadgroup float partial[32];
    auto v6 = width;
    auto v7 = 0u;
    auto v14 = (grouped == 1u);
    if (v14) {
        v6 = 2048u;
        auto v15 = (row % 4u);
        v7 = (v15 * v6);
    }
    auto v8 = (first + row);
    auto v9 = as_type<float>(0u);
    auto v10 = (lane * 4u);
    while (v10 < v6) {
        auto v17 = 0u;
        #pragma clang loop unroll(full)
        for (; v17 < 4u; v17 += 1u) {
            auto v22 = (row * v6);
            auto v21 = (v22 + v10);
            auto v20 = (v21 + v17);
            auto v19 = float(x[v20]);
            auto v23 = metal::fma(v19, v19, v9);
            v9 = v23;
        }
        auto v24 = v10;
        auto v25 = (threads * 4u);
        v10 = (v24 + v25);
    }
    auto v11 = simd_sum(v9);
    auto v27 = (lane % 32u);
    auto v26 = (v27 == 0u);
    if (v26) {
        auto v28 = (lane / 32u);
        partial[v28]=float(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v31 = (lane < 32u);
    if (v31) {
        auto v32 = as_type<float>(0u);
        auto v35 = (threads / 32u);
        auto v34 = (lane < v35);
        if (v34) {
            auto v36 = float(partial[lane]);
            v32 = v36;
        }
        auto v33 = simd_sum(v32);
        auto v37 = (lane == 0u);
        if (v37) {
            auto v41 = float(v6);
            auto v40 = (v33 / v41);
            auto v39 = (v40 + as_type<float>(897988541u));
            auto v38 = precise::rsqrt(v39);
            partial[0u]=float(v38);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v12 = float(partial[0u]);
    auto v13 = lane;
    while (v13 < v6) {
        auto v46 = (v8 * v6);
        auto v45 = (v46 + v13);
        auto v51 = (row * v6);
        auto v50 = (v51 + v13);
        auto v49 = float(x[v50]);
        auto v48 = (v49 * v12);
        auto v53 = (v7 + v13);
        auto v52 = float(scale[v53]);
        auto v47 = (v48 * v52);
        out[v45]=half(v47);
        v13 = (v13 + threads);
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
kernel void ple_temporal(device const half* h, device const half* gated, device const half* x, device const half* previous, device const half* weights, device const uint& first, device half* y, device half* window, uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]){

    auto v7 = (gid.y * 8192u);
    auto v3 = (v7 + gid.x);
    auto v8 = (gid.y == 0u);
    if (v8) {
        auto v9 = uint(first);
        for (; v9 < 9u; v9 += 1u) {
            auto v13 = (v9 - uint(first));
            auto v12 = (v13 * 8192u);
            auto v11 = (v12 + gid.x);
            auto v16 = (v9 * 8192u);
            auto v15 = (v16 + gid.x);
            auto v14 = float(previous[v15]);
            window[v11]=half(v14);
        }
    }
    auto v19 = (gid.y + 9u);
    auto v18 = (v19 >= uint(first));
    if (v18) {
        auto v23 = (gid.y + 9u);
        auto v22 = (v23 - uint(first));
        auto v21 = (v22 * 8192u);
        auto v20 = (v21 + gid.x);
        auto v24 = float(x[v3]);
        window[v20]=half(v24);
    }
    auto v4 = as_type<float>(0u);
    auto v5 = 0u;
    #pragma clang loop unroll(full)
    for (; v5 < 4u; v5 += 1u) {
        auto v29 = (v5 * 3u);
        auto v27 = (gid.y + v29);
        auto v28 = as_type<float>(0u);
        auto v30 = (v27 < 9u);
        if (v30) {
            auto v33 = (v27 * 8192u);
            auto v32 = (v33 + gid.x);
            auto v31 = float(previous[v32]);
            v28 = v31;
        } else {
            auto v37 = (v27 - 9u);
            auto v36 = (v37 * 8192u);
            auto v35 = (v36 + gid.x);
            auto v34 = float(x[v35]);
            v28 = v34;
        }
        auto v38 = v4;
        auto v40 = v28;
        auto v43 = (gid.x * 4u);
        auto v42 = (v43 + v5);
        auto v41 = float(weights[v42]);
        auto v39 = (v40 * v41);
        v4 = (v38 + v39);
    }
    auto v44 = float(gated[v3]);
    auto v45 = float(ple_silu(half(v4)));
    auto v6 = float(half(v44) + half(v45));
    auto v47 = float(h[v3]);
    auto v46 = (v47 + v6);
    y[v3]=half(v46);
}
kernel void draft_norm(device const half* x, device const float* scale, device const uint2& layout, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
constexpr uint grouped=0; uint width=layout.x,first=layout.y;
threadgroup float partial[32];
    auto v6 = width;
    auto v7 = 0u;
    auto v14 = (grouped == 1u);
    if (v14) {
        v6 = 2048u;
        auto v15 = (row % 4u);
        v7 = (v15 * v6);
    }
    auto v8 = (first + row);
    auto v9 = as_type<float>(0u);
    auto v10 = (lane * 4u);
    while (v10 < v6) {
        auto v17 = 0u;
        #pragma clang loop unroll(full)
        for (; v17 < 4u; v17 += 1u) {
            auto v22 = (row * v6);
            auto v21 = (v22 + v10);
            auto v20 = (v21 + v17);
            auto v19 = float(x[v20]);
            auto v23 = metal::fma(v19, v19, v9);
            v9 = v23;
        }
        auto v24 = v10;
        auto v25 = (threads * 4u);
        v10 = (v24 + v25);
    }
    auto v11 = simd_sum(v9);
    auto v27 = (lane % 32u);
    auto v26 = (v27 == 0u);
    if (v26) {
        auto v28 = (lane / 32u);
        partial[v28]=float(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v31 = (lane < 32u);
    if (v31) {
        auto v32 = as_type<float>(0u);
        auto v35 = (threads / 32u);
        auto v34 = (lane < v35);
        if (v34) {
            auto v36 = float(partial[lane]);
            v32 = v36;
        }
        auto v33 = simd_sum(v32);
        auto v37 = (lane == 0u);
        if (v37) {
            auto v41 = float(v6);
            auto v40 = (v33 / v41);
            auto v39 = (v40 + as_type<float>(897988541u));
            auto v38 = precise::rsqrt(v39);
            partial[0u]=float(v38);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v12 = float(partial[0u]);
    auto v13 = lane;
    while (v13 < v6) {
        auto v46 = (v8 * v6);
        auto v45 = (v46 + v13);
        auto v51 = (row * v6);
        auto v50 = (v51 + v13);
        auto v49 = float(x[v50]);
        auto v48 = (v49 * v12);
        auto v53 = (v7 + v13);
        auto v52 = float(scale[v53]);
        auto v47 = (v48 * v52);
        out[v45]=half(v47);
        v13 = (v13 + threads);
    }
}
kernel void draft_norm_float(device const float* x, device const float* scale, device const uint2& layout, device half* out, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
constexpr uint grouped=0; uint width=layout.x,first=layout.y;
threadgroup float partial[32];
    auto v6 = width;
    auto v7 = 0u;
    auto v14 = (grouped == 1u);
    if (v14) {
        v6 = 2048u;
        auto v15 = (row % 4u);
        v7 = (v15 * v6);
    }
    auto v8 = (first + row);
    auto v9 = as_type<float>(0u);
    auto v10 = (lane * 4u);
    while (v10 < v6) {
        auto v17 = 0u;
        #pragma clang loop unroll(full)
        for (; v17 < 4u; v17 += 1u) {
            auto v22 = (row * v6);
            auto v21 = (v22 + v10);
            auto v20 = (v21 + v17);
            auto v19 = float(x[v20]);
            auto v23 = metal::fma(v19, v19, v9);
            v9 = v23;
        }
        auto v24 = v10;
        auto v25 = (threads * 4u);
        v10 = (v24 + v25);
    }
    auto v11 = simd_sum(v9);
    auto v27 = (lane % 32u);
    auto v26 = (v27 == 0u);
    if (v26) {
        auto v28 = (lane / 32u);
        partial[v28]=float(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v31 = (lane < 32u);
    if (v31) {
        auto v32 = as_type<float>(0u);
        auto v35 = (threads / 32u);
        auto v34 = (lane < v35);
        if (v34) {
            auto v36 = float(partial[lane]);
            v32 = v36;
        }
        auto v33 = simd_sum(v32);
        auto v37 = (lane == 0u);
        if (v37) {
            auto v41 = float(v6);
            auto v40 = (v33 / v41);
            auto v39 = (v40 + as_type<float>(897988541u));
            auto v38 = precise::rsqrt(v39);
            partial[0u]=float(v38);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v12 = float(partial[0u]);
    auto v13 = lane;
    while (v13 < v6) {
        auto v46 = (v8 * v6);
        auto v45 = (v46 + v13);
        auto v51 = (row * v6);
        auto v50 = (v51 + v13);
        auto v49 = float(x[v50]);
        auto v48 = (v49 * v12);
        auto v53 = (v7 + v13);
        auto v52 = float(scale[v53]);
        auto v47 = (v48 * v52);
        out[v45]=half(v47);
        v13 = (v13 + threads);
    }
}
kernel void draft_confidence(device const half* logits, device const uint& count, device float* confidence, uint t [[thread_index_in_threadgroup]]){
threadgroup float scratch[32];
    auto v2 = float(logits[0u]);
    auto v3 = t;
    for (; v3 < uint(count); v3 += 1024u) {
        auto v10 = v2;
        auto v11 = float(logits[v3]);
        auto v9 = max(v10,v11);
        v2 = v9;
    }
    auto v4 = simd_max(v2);
    auto v13 = (t % 32u);
    auto v12 = (v13 == 0u);
    if (v12) {
        auto v14 = (t / 32u);
        scratch[v14]=v4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v18 = (t % 32u);
    auto v17 = scratch[v18];
    auto v5 = simd_max(v17);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v6 = as_type<float>(0u);
    v3 = t;
    for (; v3 < uint(count); v3 += 1024u) {
        auto v21 = v6;
        auto v24 = float(logits[v3]);
        auto v23 = (v24 - v5);
        auto v22 = metal::fast::exp(v23);
        v6 = (v21 + v22);
    }
    auto v7 = simd_sum(v6);
    auto v26 = (t % 32u);
    auto v25 = (v26 == 0u);
    if (v25) {
        auto v27 = (t / 32u);
        scratch[v27]=v7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v30 = (t < 32u);
    if (v30) {
        auto v32 = scratch[t];
        auto v31 = simd_sum(v32);
        auto v33 = (t == 0u);
        if (v33) {
            auto v34 = (as_type<float>(1065353216u) / v31);
            confidence[0]=v34;
        }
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
{
half channels[4];
    auto v7 = (thread_position_in_grid.y >= uint(length));
    if (v7) {
        return;
    }
    auto v9 = (thread_position_in_grid.z * 128u);
    auto v10 = (thread_position_in_grid.x * 4u);
    auto v4 = (v9 + v10);
    auto v5 = as_type<float>(0u);
    auto v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v12 = (v4 + v6);
        auto v13 = as_type<float>(0u);
        auto v14 = 0u;
        #pragma clang loop unroll(full)
        for (; v14 < 4u; v14 += 1u) {
            auto v17 = (thread_position_in_grid.y + v14);
            auto v18 = as_type<float>(0u);
            auto v19 = (v17 < 3u);
            if (v19) {
                auto v22 = (v17 * 8192u);
                auto v21 = (v22 + v12);
                auto v20 = float(previous[v21]);
                v18 = v20;
            } else {
                auto v26 = (v17 - 3u);
                auto v25 = (v26 * 8192u);
                auto v24 = (v25 + v12);
                auto v23 = float(qkv[v24]);
                v18 = v23;
            }
            auto v27 = v13;
            auto v29 = v18;
            auto v32 = (v12 * 4u);
            auto v31 = (v32 + v14);
            auto v30 = float(conv[v31]);
            auto v28 = (v29 * v30);
            v13 = (v27 + v28);
        }
        auto v15 = float(gdn_silu(half(v13)));
        channels[v6]=half(v15);
        auto v35 = v5;
        auto v37 = (v15 * v15);
        auto v36 = float(half(v37));
        auto v34 = float(half(v35) + half(v36));
        v5 = v34;
        auto v38 = (thread_position_in_grid.y == 0u);
        if (v38) {
            auto v39 = uint(length);
            for (; v39 < 3u; v39 += 1u) {
                auto v43 = (v39 - uint(length));
                auto v42 = (v43 * 8192u);
                auto v41 = (v42 + v12);
                auto v46 = (v39 * 8192u);
                auto v45 = (v46 + v12);
                auto v44 = float(previous[v45]);
                history[v41]=half(v44);
            }
        }
        auto v49 = (thread_position_in_grid.y + 3u);
        auto v48 = (v49 >= uint(length));
        if (v48) {
            auto v53 = (thread_position_in_grid.y + 3u);
            auto v52 = (v53 - uint(length));
            auto v51 = (v52 * 8192u);
            auto v50 = (v51 + v12);
            auto v56 = (thread_position_in_grid.y * 8192u);
            auto v55 = (v56 + v12);
            auto v54 = float(qkv[v55]);
            history[v50]=half(v54);
        }
    }
    v6 = 0u;
    auto v58 = (thread_position_in_grid.z < 32u);
    if (v58) {
        auto v62 = float(simd_sum(half(v5)));
        auto v61 = float(half(v62) + half(as_type<float>(897988541u)));
        auto v60 = precise::rsqrt(v61);
        auto v59 = float(half(v60));
        for (; v6 < 4u; v6 += 1u) {
            auto v67 = (thread_position_in_grid.y * 2048u);
            auto v68 = (v4 % 2048u);
            auto v66 = (v67 + v68);
            auto v64 = (v66 + v6);
            auto v70 = float(channels[v6]);
            auto v69 = (v70 * v59);
            auto v65 = float(half(v69));
            auto v71 = (thread_position_in_grid.z < 16u);
            if (v71) {
                auto v73 = float(half(as_type<float>(1035273459u)));
                auto v72 = (v65 * v73);
                q[v64]=half(v72);
            } else {
                k[v64]=half(v65);
            }
        }
    } else {
        for (; v6 < 4u; v6 += 1u) {
            auto v80 = (thread_position_in_grid.y * 4096u);
            auto v79 = (v80 + v4);
            auto v78 = (v79 - 4096u);
            auto v77 = (v78 + v6);
            auto v81 = float(channels[v6]);
            v[v77]=half(v81);
        }
    }
}
{
uint3 pos = thread_position_in_grid;
    auto v12 = (pos.z != 0u);
    if (v12) {
        return;
    }
    auto v13 = (pos.y * 32u);
    auto v3 = (v13 + pos.x);
    auto v14 = float(a[v3]);
    auto v15 = float(bias[pos.x]);
    auto v4 = float(half(v14) + half(v15));
    auto v17 = abs(v4);
    auto v16 = (as_type<float>(3212836864u) * v17);
    auto v5 = float(exp(half(v16)));
    auto v6 = (as_type<float>(1065353216u) + v5);
    auto v7 = v5;
    auto v18 = (v6 > as_type<float>(1065353216u));
    if (v18) {
        auto v20 = log(v6);
        auto v21 = (v6 - as_type<float>(1065353216u));
        auto v19 = (v20 / v21);
        v7 = (v5 * v19);
    }
    auto v23 = max(v4, 0.f);
    auto v22 = (v23 + v7);
    auto v8 = float(half(v22));
    auto v28 = float(log_a[pos.x]);
    auto v27 = precise::exp(v28);
    auto v26 = (as_type<float>(3212836864u) * v27);
    auto v25 = (v26 * v8);
    auto v24 = precise::exp(v25);
    decay[v3] = v24;
    auto v9 = float(b[v3]);
    auto v32 = abs(v9);
    auto v31 = float(precise::exp(half(v32)));
    auto v30 = (as_type<float>(1065353216u) + v31);
    auto v10 = (as_type<float>(1065353216u) / v30);
    auto v11 = (as_type<float>(1065353216u) - v10);
    auto v33 = (v9 < as_type<float>(0u));
    if (v33) {
        v11 = v10;
    }
    beta[v3] = half(v11);
}
}
kernel void prepare(device const half* qkv, device const half* previous, device const half* conv, device const half* log_a, device const half* a, device const half* bias, device const half* b, device half* q, device half* k, device half* v, device half* history, device float* decay, device half* beta, uint3 thread_position_in_grid [[thread_position_in_grid]], uint3 size [[threads_per_threadgroup]]){
uint length=size.y;
{
half channels[4];
    auto v7 = (thread_position_in_grid.y >= uint(length));
    if (v7) {
        return;
    }
    auto v9 = (thread_position_in_grid.z * 128u);
    auto v10 = (thread_position_in_grid.x * 4u);
    auto v4 = (v9 + v10);
    auto v5 = as_type<float>(0u);
    auto v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v12 = (v4 + v6);
        auto v13 = as_type<float>(0u);
        auto v14 = 0u;
        #pragma clang loop unroll(full)
        for (; v14 < 4u; v14 += 1u) {
            auto v17 = (thread_position_in_grid.y + v14);
            auto v18 = as_type<float>(0u);
            auto v19 = (v17 < 3u);
            if (v19) {
                auto v22 = (v17 * 8192u);
                auto v21 = (v22 + v12);
                auto v20 = float(previous[v21]);
                v18 = v20;
            } else {
                auto v26 = (v17 - 3u);
                auto v25 = (v26 * 8192u);
                auto v24 = (v25 + v12);
                auto v23 = float(qkv[v24]);
                v18 = v23;
            }
            auto v27 = v13;
            auto v29 = v18;
            auto v32 = (v12 * 4u);
            auto v31 = (v32 + v14);
            auto v30 = float(conv[v31]);
            auto v28 = (v29 * v30);
            v13 = (v27 + v28);
        }
        auto v15 = float(gdn_silu(half(v13)));
        channels[v6]=half(v15);
        auto v35 = v5;
        auto v37 = (v15 * v15);
        auto v36 = float(half(v37));
        auto v34 = float(half(v35) + half(v36));
        v5 = v34;
        auto v38 = (thread_position_in_grid.y == 0u);
        if (v38) {
            auto v39 = uint(length);
            for (; v39 < 3u; v39 += 1u) {
                auto v43 = (v39 - uint(length));
                auto v42 = (v43 * 8192u);
                auto v41 = (v42 + v12);
                auto v46 = (v39 * 8192u);
                auto v45 = (v46 + v12);
                auto v44 = float(previous[v45]);
                history[v41]=half(v44);
            }
        }
        auto v49 = (thread_position_in_grid.y + 3u);
        auto v48 = (v49 >= uint(length));
        if (v48) {
            auto v53 = (thread_position_in_grid.y + 3u);
            auto v52 = (v53 - uint(length));
            auto v51 = (v52 * 8192u);
            auto v50 = (v51 + v12);
            auto v56 = (thread_position_in_grid.y * 8192u);
            auto v55 = (v56 + v12);
            auto v54 = float(qkv[v55]);
            history[v50]=half(v54);
        }
    }
    v6 = 0u;
    auto v58 = (thread_position_in_grid.z < 32u);
    if (v58) {
        auto v62 = float(simd_sum(half(v5)));
        auto v61 = float(half(v62) + half(as_type<float>(897988541u)));
        auto v60 = precise::rsqrt(v61);
        auto v59 = float(half(v60));
        for (; v6 < 4u; v6 += 1u) {
            auto v67 = (thread_position_in_grid.y * 2048u);
            auto v68 = (v4 % 2048u);
            auto v66 = (v67 + v68);
            auto v64 = (v66 + v6);
            auto v70 = float(channels[v6]);
            auto v69 = (v70 * v59);
            auto v65 = float(half(v69));
            auto v71 = (thread_position_in_grid.z < 16u);
            if (v71) {
                auto v73 = float(half(as_type<float>(1035273459u)));
                auto v72 = (v65 * v73);
                q[v64]=half(v72);
            } else {
                k[v64]=half(v65);
            }
        }
    } else {
        for (; v6 < 4u; v6 += 1u) {
            auto v80 = (thread_position_in_grid.y * 4096u);
            auto v79 = (v80 + v4);
            auto v78 = (v79 - 4096u);
            auto v77 = (v78 + v6);
            auto v81 = float(channels[v6]);
            v[v77]=half(v81);
        }
    }
}
{
uint3 pos = thread_position_in_grid;
    auto v12 = (pos.z != 0u);
    if (v12) {
        return;
    }
    auto v13 = (pos.y * 32u);
    auto v3 = (v13 + pos.x);
    auto v14 = float(a[v3]);
    auto v15 = float(bias[pos.x]);
    auto v4 = float(half(v14) + half(v15));
    auto v17 = abs(v4);
    auto v16 = (as_type<float>(3212836864u) * v17);
    auto v5 = float(exp(half(v16)));
    auto v6 = (as_type<float>(1065353216u) + v5);
    auto v7 = v5;
    auto v18 = (v6 > as_type<float>(1065353216u));
    if (v18) {
        auto v20 = log(v6);
        auto v21 = (v6 - as_type<float>(1065353216u));
        auto v19 = (v20 / v21);
        v7 = (v5 * v19);
    }
    auto v23 = max(v4, 0.f);
    auto v22 = (v23 + v7);
    auto v8 = float(half(v22));
    auto v28 = float(log_a[pos.x]);
    auto v27 = precise::exp(v28);
    auto v26 = (as_type<float>(3212836864u) * v27);
    auto v25 = (v26 * v8);
    auto v24 = precise::exp(v25);
    decay[v3] = v24;
    auto v9 = float(b[v3]);
    auto v32 = abs(v9);
    auto v31 = float(precise::exp(half(v32)));
    auto v30 = (as_type<float>(1065353216u) + v31);
    auto v10 = (as_type<float>(1065353216u) / v30);
    auto v11 = (as_type<float>(1065353216u) - v10);
    auto v33 = (v9 < as_type<float>(0u));
    if (v33) {
        v11 = v10;
    }
    beta[v3] = half(v11);
}
}
[[max_total_threads_per_threadgroup(256)]]
kernel void fused_prompt(device const half* q, device const half* k, device const half* v, device half* out, uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]){
half2 query[16];
    float2 result[16];
    threadgroup half cache[24*256];
    threadgroup float4 sums[256];
    simdgroup_float8x8 lo,hi,acc;
    simdgroup_half8x8 left,right0,right1,v0,v1;
    float4 a;
    auto v18 = M_LOG2E_F;
    auto v4 = (v18 / as_type<float>(1098907648u));
    auto v5 = (warp % 2u);
    auto v6 = (warp / 2u);
    auto v19 = (warp * 32u);
    auto v7 = (v19 + lane);
    auto v21 = (lane & 16u);
    auto v20 = (v21 / 4u);
    auto v23 = (lane / 2u);
    auto v22 = (v23 & 3u);
    auto v8 = (v20 + v22);
    auto v25 = (lane / 2u);
    auto v24 = (v25 & 4u);
    auto v27 = (lane & 1u);
    auto v26 = (2u * v27);
    auto v9 = (v24 + v26);
    auto v29 = (tile.x * 32u);
    auto v30 = (v6 * 8u);
    auto v28 = (v29 + v30);
    auto v10 = (v28 + v8);
    auto v34 = (tile.y * 2048u);
    auto v33 = (v34 + v10);
    auto v32 = (v33 * 256u);
    auto v35 = (v5 * 128u);
    auto v31 = (v32 + v35);
    auto v11 = (v31 + v9);
    auto v37 = (tile.y / 8u);
    auto v36 = (v37 * 2048u);
    auto v12 = (v36 * 256u);
    auto v38 = (tile.y / 8u);
    auto v13 = (v38 * 256u);
    auto v14 = -FLT_MAX;
    auto v15 = as_type<float>(0u);
    auto v16 = 0u;
    #pragma clang loop unroll(full)
    for (; v16 < 16u; v16 += 1u) {
        result[v16]=0.f;
        auto v41 = v16;
        auto v43 = (v16 * 8u);
        auto v42 = (v11 + v43);
        query[v41]=*(device const half2*)(q+v42);
    }
    auto v17 = 0u;
    while (true) {
        auto v46 = v17;
        auto v48 = (tile.x * 32u);
        auto v47 = (v48 + 32u);
        auto v45 = (v46 < v47);
        if (v45) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v49 = 0u;
            #pragma clang loop unroll(full)
            for (; v49 < 16u; v49 += 4u) {
                auto v63 = (v7 % 64u);
                auto v60 = (v63 * 4u);
                auto v64 = (v7 / 64u);
                auto v61 = (v64 + v49);
                auto v62 = 0u;
                #pragma clang loop unroll(full)
                for (; v62 < 4u; v62 += 1u) {
                    auto v68 = (v60 + v62);
                    auto v67 = (v68 * 24u);
                    auto v66 = (v67 + v61);
                    auto v73 = (v17 + v61);
                    auto v72 = (v73 * 256u);
                    auto v71 = (v12 + v72);
                    auto v70 = (v71 + v60);
                    auto v69 = (v70 + v62);
                    cache[v66]=k[v69];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lo=make_filled_simdgroup_matrix<float,8,8>(0.f),hi=lo;
            v16 = 0u;
            #pragma clang loop unroll(full)
            for (; v16 < 16u; v16 += 1u) {
                reinterpret_cast<thread half2&>(left.thread_elements())=query[v16];
                auto v83 = (v5 * 128u);
                auto v84 = (v16 * 8u);
                auto v82 = (v83 + v84);
                auto v81 = (v82 + v8);
                auto v80 = (v81 * 24u);
                auto v78 = (v80 + v9);
                auto v85 = (v78 + 8u);
                reinterpret_cast<thread half2&>(right0.thread_elements())=*(threadgroup half2*)(cache+v78),reinterpret_cast<thread half2&>(right1.thread_elements())=*(threadgroup half2*)(cache+v85);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(lo,left,right0,lo),simdgroup_multiply_accumulate(hi,left,right1,hi);
            }
            sums[v7]=float4(reinterpret_cast<thread float2&>(lo.thread_elements()),reinterpret_cast<thread float2&>(hi.thread_elements()));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v92 = (v6 * 64u);
            auto v94 = (1u - v5);
            auto v93 = (v94 * 32u);
            auto v91 = (v92 + v93);
            auto v50 = (v91 + lane);
            v16 = 0u;
            #pragma clang loop unroll(full)
            for (; v16 < 4u; v16 += 1u) {
                auto v96 = v16;
                auto v99 = sums[v7][v16];
                auto v100 = sums[v50][v16];
                auto v98 = (v99 + v100);
                auto v97 = (v98 * v4);
                a[v96]=v97;
            }
            auto v103 = v17;
            auto v104 = (tile.x * 32u);
            auto v102 = (v103 >= v104);
            if (v102) {
                v16 = 0u;
                #pragma clang loop unroll(full)
                for (; v16 < 4u; v16 += 1u) {
                    auto v110 = v17;
                    auto v112 = (v16 / 2u);
                    auto v111 = (v112 * 8u);
                    auto v109 = (v110 + v111);
                    auto v108 = (v109 + v9);
                    auto v113 = (v16 % 2u);
                    auto v107 = (v108 + v113);
                    auto v106 = (v107 > v10);
                    if (v106) {
                        a[v16]=-INFINITY;
                    }
                }
            }
            auto v51 = (v7 / 16u);
            auto v115 = (v7 % 16u);
            auto v52 = (v115 * 8u);
            auto v53 = 0u;
            #pragma clang loop unroll(full)
            for (; v53 < 2u; v53 += 1u) {
                auto v119 = (v53 * 128u);
                auto v117 = (v52 + v119);
                auto v122 = (v17 + v51);
                auto v121 = (v122 * 512u);
                auto v120 = (v13 + v121);
                auto v118 = (v120 + v117);
                auto v124 = (v51 * 264u);
                auto v123 = (v124 + v117);
                *(threadgroup half4*)(cache+v123)=*(device const half4*)(v+v118);
                auto v128 = (v51 * 264u);
                auto v127 = (v128 + v117);
                auto v126 = (v127 + 4u);
                auto v129 = (v118 + 4u);
                *(threadgroup half4*)(cache+v126)=*(device const half4*)(v+v129);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v132 = v14;
            auto v135 = float(a[0u]);
            auto v136 = float(a[1u]);
            auto v134 = max(v135,v136);
            auto v138 = float(a[2u]);
            auto v139 = float(a[3u]);
            auto v137 = max(v138,v139);
            auto v133 = max(v134,v137);
            auto v54 = max(v132,v133);
            auto v141 = v54;
            auto v142 = simd_shuffle_xor(v54,ushort(1u));
            auto v140 = max(v141,v142);
            v54 = v140;
            auto v144 = v54;
            auto v145 = simd_shuffle_xor(v54,ushort(8u));
            auto v143 = max(v144,v145);
            v54 = v143;
            auto v146 = (v14 - v54);
            auto v55 = fast::exp2(v146);
            v16 = 0u;
            #pragma clang loop unroll(full)
            for (; v16 < 4u; v16 += 1u) {
                auto v148 = v16;
                auto v151 = float(a[v16]);
                auto v150 = (v151 - v54);
                auto v149 = fast::exp2(v150);
                a[v148]=v149;
            }
            reinterpret_cast<thread float2&>(lo.thread_elements())=a.xy,reinterpret_cast<thread float2&>(hi.thread_elements())=a.zw;
            auto v154 = float(a[0u]);
            auto v155 = float(a[1u]);
            auto v56 = (v154 + v155);
            auto v156 = float(a[2u]);
            auto v157 = float(a[3u]);
            auto v57 = (v156 + v157);
            auto v158 = v56;
            auto v159 = simd_shuffle_xor(v56,ushort(1u));
            v56 = (v158 + v159);
            auto v160 = v57;
            auto v161 = simd_shuffle_xor(v57,ushort(1u));
            v57 = (v160 + v161);
            auto v162 = v56;
            auto v163 = simd_shuffle_xor(v56,ushort(8u));
            v56 = (v162 + v163);
            auto v164 = v57;
            auto v165 = simd_shuffle_xor(v57,ushort(8u));
            v57 = (v164 + v165);
            auto v167 = v15;
            auto v168 = (v56 + v57);
            auto v166 = metal::fma(v167, v55, v168);
            v15 = v166;
            auto v169 = v54;
            v14 = v169;
            v16 = 0u;
            #pragma clang loop unroll(full)
            for (; v16 < 16u; v16 += 1u) {
                reinterpret_cast<thread float2&>(acc.thread_elements())=result[v16]*v55;
                auto v175 = (v8 * 264u);
                auto v176 = (v5 * 128u);
                auto v174 = (v175 + v176);
                auto v177 = (v16 * 8u);
                auto v173 = (v174 + v177);
                auto v171 = (v173 + v9);
                auto v179 = (8u * 264u);
                auto v178 = (v171 + v179);
                reinterpret_cast<thread half2&>(v0.thread_elements())=*(threadgroup half2*)(cache+v171),reinterpret_cast<thread half2&>(v1.thread_elements())=*(threadgroup half2*)(cache+v178);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(acc,lo,v0,acc),simdgroup_multiply_accumulate(acc,hi,v1,acc);
                result[v16]=reinterpret_cast<thread float2&>(acc.thread_elements());
            }
            v17 = (v17 + 16u);
        } else {
            break;
        }
    }
    v16 = 0u;
    #pragma clang loop unroll(full)
    for (; v16 < 16u; v16 += 1u) {
        auto v186 = (v16 * 8u);
        auto v185 = (v11 + v186);
        auto v188 = result[v16][0u];
        auto v187 = (v188 / v15);
        auto v190 = result[v16][1u];
        auto v189 = (v190 / v15);
        *(device half2*)(out+v185)=half2(v187,v189);
    }
}
kernel void choose_blocks(device const float* scores, device const int& start, device const uint& capacity, device uint* selected, uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
constexpr uint take=512;
#define SCORE_BITS(x) as_type<uint>(abs(x))
uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
constexpr uint tx=0,tiles=1,tile=1,local_pass=0,merge_pass=0;
auto base=scores;
#define EMIT(slot,id) selected[dst+(slot)]=(id)
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void order_blocks(device const float* score, device const uint& stride, device const uint* selected, device uint* ordered, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]){
threadgroup uint2 items[512];
    auto v3 = lane;
    for (; v3 < 512u; v3 += 256u) {
        auto v8 = (row * 512u);
        auto v7 = (v8 + v3);
        auto v6 = selected[v7];
        auto v9 = v3;
        auto v12 = (row * stride);
        auto v11 = (v12 + v6);
        auto v10 = as_type<uint>(abs(score[v11]));
        items[v9]=uint2(v10,v6);
    }
    auto v4 = 2u;
    while (true) {
        auto v14 = (v4 <= 512u);
        if (v14) {
            auto v15 = (v4 / 2u);
            for (; v15 > 0u; v15 /= 2u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto v25 = (2u * lane);
                auto v27 = (v15 - 1u);
                auto v26 = (lane & v27);
                auto v17 = (v25 - v26);
                auto v18 = (v17 + v15);
                auto v19 = items[v17].x;
                auto v20 = items[v18].x;
                auto v21 = items[v17].y;
                auto v22 = items[v18].y;
                auto v23 = (v19 > v20);
                auto v28 = (v19 == v20);
                if (v28) {
                    v23 = (v21 > v22);
                }
                auto v30 = v23;
                auto v32 = (v17 & v4);
                auto v31 = (v32 != 0u);
                auto v29 = (v30 != v31);
                if (v29) {
                    items[v17]=uint2(v20,v22);
                    items[v18]=uint2(v19,v21);
                }
            }
            v4 = (v4 * 2u);
        } else {
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v3 = lane;
    for (; v3 < 512u; v3 += 256u) {
        auto v38 = (row * 512u);
        auto v37 = (v38 + v3);
        auto v39 = items[v3].y;
        ordered[v37]=v39;
    }
}
kernel void causal_mask(device const uint* indices, device const int& start, device const uint& stride, device bool* mask, uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){

    auto v8 = (uint(start) + threadgroup_position_in_grid.y);
    auto v4 = (v8 + 1u);
    auto v5 = (threadgroup_position_in_grid.y * stride);
    auto v6 = thread_index_in_threadgroup;
    for (; v6 < stride; v6 += 512u) {
        auto v10 = 0u;
        auto v11 = (v4 < 2048u);
        if (v11) {
            auto v12 = (v6 < v4);
            if (v12) {
                v10 = 1u;
            }
        }
        auto v13 = (v5 + v6);
        mask[v13]=bool(v10);
    }
    auto v15 = (v4 < 2048u);
    if (v15) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_device);
    auto v19 = (threadgroup_position_in_grid.y * 512u);
    auto v18 = (v19 + thread_index_in_threadgroup);
    auto v17 = indices[v18];
    auto v7 = (v17 * 4u);
    v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v22 = (v5 + v7);
        auto v21 = (v22 + v6);
        mask[v21]=bool(1u);
    }
    auto v25 = (v4 % 4u);
    auto v24 = (thread_index_in_threadgroup < v25);
    if (v24) {
        auto v28 = (v5 + v4);
        auto v27 = (v28 - 1u);
        auto v26 = (v27 - thread_index_in_threadgroup);
        mask[v26]=bool(1u);
    }
}
kernel void pool_keys(device const half* x, device half* keys, uint block [[threadgroup_position_in_grid]], uint column [[thread_index_in_threadgroup]]){

    auto v2 = as_type<float>(0u);
    auto v3 = 0u;
    #pragma clang loop unroll(full)
    for (; v3 < 4u; v3 += 1u) {
        auto v5 = v2;
        auto v10 = (block * 4u);
        auto v9 = (v10 + v3);
        auto v8 = (v9 * 128u);
        auto v7 = (v8 + column);
        auto v6 = float(x[v7]);
        v2 = (v5 + v6);
    }
    auto v12 = (block * 128u);
    auto v11 = (v12 + column);
    auto v13 = (v2 * as_type<float>(1048576000u));
    keys[v11]=half(v13);
}
kernel void prompt_score(device const half* q, device const half* keys, device const int& blocks, device const int& rows, device float* scores, uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]){
constexpr uint prompt=1;
simdgroup_float8x8 a,b,acc;
    threadgroup float dot[128];
    float sum[2]={};
    auto v6 = sqrt(as_type<float>(1124073472u));
    auto v14 = (lane & 16u);
    auto v13 = (v14 / 4u);
    auto v16 = (lane / 2u);
    auto v15 = (v16 & 3u);
    auto v7 = (v13 + v15);
    auto v18 = (lane / 2u);
    auto v17 = (v18 & 4u);
    auto v20 = (lane & 1u);
    auto v19 = (2u * v20);
    auto v8 = (v17 + v19);
    auto v21 = (group.y * 8u);
    auto v9 = (v21 + v7);
    auto v22 = (group.x * 8u);
    auto v10 = (v22 + v8);
    auto v11 = 0u;
    auto v12 = 8u;
    auto v23 = (prompt != 0u);
    if (v23) {
        v12 = uint(rows);
    }
    while (true) {
        auto v25 = v11;
        auto v26 = (4u * uint(rows));
        auto v24 = (v25 < v26);
        if (v24) {
            auto v27 = (v11 + v9);
            auto v29 = (prompt != 0u);
            if (v29) {
                auto v30 = (v9 >= uint(rows));
                if (v30) {
                    v27 = (4u * uint(rows));
                }
            }
            acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
            auto v28 = 0u;
            #pragma clang loop unroll(full)
            for (; v28 < 128u; v28 += 8u) {
                auto v33 = 0u;
                #pragma clang loop unroll(full)
                for (; v33 < 2u; v33 += 1u) {
                    auto v35 = as_type<float>(0u);
                    auto v36 = as_type<float>(0u);
                    auto v38 = v27;
                    auto v39 = (uint(rows) * 4u);
                    auto v37 = (v38 < v39);
                    if (v37) {
                        auto v44 = (v27 * 128u);
                        auto v43 = (v44 + v28);
                        auto v42 = (v43 + v8);
                        auto v41 = (v42 + v33);
                        auto v40 = float(q[v41]);
                        v35 = v40;
                    }
                    auto v46 = (v10 + v33);
                    auto v45 = (v46 < uint(blocks));
                    if (v45) {
                        auto v51 = (v10 + v33);
                        auto v50 = (v51 * 128u);
                        auto v49 = (v50 + v28);
                        auto v48 = (v49 + v7);
                        auto v47 = float(keys[v48]);
                        v36 = v47;
                    }
                    a.thread_elements()[v33]=v35;
                    b.thread_elements()[v33]=v36;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
            auto v55 = (prompt != 0u);
            if (v55) {
                auto v57 = float(sum[0u]);
                auto v59 = acc.thread_elements()[0u];
                auto v58 = max(v59, 0.f);
                auto v56 = (v57 + v58);
                sum[0u]=v56;
                auto v62 = float(sum[1u]);
                auto v64 = acc.thread_elements()[1u];
                auto v63 = max(v64, 0.f);
                auto v61 = (v62 + v63);
                sum[1u]=v61;
            } else {
                auto v66 = (v11 * 8u);
                simdgroup_store(acc,dot+v66,8);
            }
            v11 = (v11 + v12);
        } else {
            break;
        }
    }
    auto v68 = (prompt != 0u);
    if (v68) {
        auto v69 = (v9 < uint(rows));
        if (v69) {
            auto v70 = 0u;
            #pragma clang loop unroll(full)
            for (; v70 < 2u; v70 += 1u) {
                auto v73 = (v10 + v70);
                auto v72 = (v73 < uint(blocks));
                if (v72) {
                    auto v76 = (v9 * uint(blocks));
                    auto v75 = (v76 + v10);
                    auto v74 = (v75 + v70);
                    auto v78 = float(sum[v70]);
                    auto v77 = (v78 / v6);
                    scores[v74]=v77;
                }
            }
        }
    } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto v80 = (lane / 8u);
        auto v83 = (group.x * 8u);
        auto v84 = (lane % 8u);
        auto v81 = (v83 + v84);
        auto v85 = (v80 < uint(rows));
        if (v85) {
            auto v86 = (v81 < uint(blocks));
            if (v86) {
                auto v87 = as_type<float>(0u);
                auto v88 = 0u;
                #pragma clang loop unroll(full)
                for (; v88 < 4u; v88 += 1u) {
                    auto v90 = v87;
                    auto v96 = (v88 * uint(rows));
                    auto v95 = (v96 + v80);
                    auto v94 = (v95 * 8u);
                    auto v97 = (lane % 8u);
                    auto v93 = (v94 + v97);
                    auto v92 = float(dot[v93]);
                    auto v91 = max(v92, 0.f);
                    v87 = (v90 + v91);
                }
                auto v99 = (v80 * uint(blocks));
                auto v98 = (v99 + v81);
                auto v100 = (v87 / v6);
                scores[v98]=v100;
            }
        }
    }
}
kernel void index_score(device const half* q, device const half* keys, device const int& blocks, device const int& rows, device float* scores, uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]){
constexpr uint prompt=0;
simdgroup_float8x8 a,b,acc;
    threadgroup float dot[128];
    float sum[2]={};
    auto v6 = sqrt(as_type<float>(1124073472u));
    auto v14 = (lane & 16u);
    auto v13 = (v14 / 4u);
    auto v16 = (lane / 2u);
    auto v15 = (v16 & 3u);
    auto v7 = (v13 + v15);
    auto v18 = (lane / 2u);
    auto v17 = (v18 & 4u);
    auto v20 = (lane & 1u);
    auto v19 = (2u * v20);
    auto v8 = (v17 + v19);
    auto v21 = (group.y * 8u);
    auto v9 = (v21 + v7);
    auto v22 = (group.x * 8u);
    auto v10 = (v22 + v8);
    auto v11 = 0u;
    auto v12 = 8u;
    auto v23 = (prompt != 0u);
    if (v23) {
        v12 = uint(rows);
    }
    while (true) {
        auto v25 = v11;
        auto v26 = (4u * uint(rows));
        auto v24 = (v25 < v26);
        if (v24) {
            auto v27 = (v11 + v9);
            auto v29 = (prompt != 0u);
            if (v29) {
                auto v30 = (v9 >= uint(rows));
                if (v30) {
                    v27 = (4u * uint(rows));
                }
            }
            acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
            auto v28 = 0u;
            #pragma clang loop unroll(full)
            for (; v28 < 128u; v28 += 8u) {
                auto v33 = 0u;
                #pragma clang loop unroll(full)
                for (; v33 < 2u; v33 += 1u) {
                    auto v35 = as_type<float>(0u);
                    auto v36 = as_type<float>(0u);
                    auto v38 = v27;
                    auto v39 = (uint(rows) * 4u);
                    auto v37 = (v38 < v39);
                    if (v37) {
                        auto v44 = (v27 * 128u);
                        auto v43 = (v44 + v28);
                        auto v42 = (v43 + v8);
                        auto v41 = (v42 + v33);
                        auto v40 = float(q[v41]);
                        v35 = v40;
                    }
                    auto v46 = (v10 + v33);
                    auto v45 = (v46 < uint(blocks));
                    if (v45) {
                        auto v51 = (v10 + v33);
                        auto v50 = (v51 * 128u);
                        auto v49 = (v50 + v28);
                        auto v48 = (v49 + v7);
                        auto v47 = float(keys[v48]);
                        v36 = v47;
                    }
                    a.thread_elements()[v33]=v35;
                    b.thread_elements()[v33]=v36;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
            auto v55 = (prompt != 0u);
            if (v55) {
                auto v57 = float(sum[0u]);
                auto v59 = acc.thread_elements()[0u];
                auto v58 = max(v59, 0.f);
                auto v56 = (v57 + v58);
                sum[0u]=v56;
                auto v62 = float(sum[1u]);
                auto v64 = acc.thread_elements()[1u];
                auto v63 = max(v64, 0.f);
                auto v61 = (v62 + v63);
                sum[1u]=v61;
            } else {
                auto v66 = (v11 * 8u);
                simdgroup_store(acc,dot+v66,8);
            }
            v11 = (v11 + v12);
        } else {
            break;
        }
    }
    auto v68 = (prompt != 0u);
    if (v68) {
        auto v69 = (v9 < uint(rows));
        if (v69) {
            auto v70 = 0u;
            #pragma clang loop unroll(full)
            for (; v70 < 2u; v70 += 1u) {
                auto v73 = (v10 + v70);
                auto v72 = (v73 < uint(blocks));
                if (v72) {
                    auto v76 = (v9 * uint(blocks));
                    auto v75 = (v76 + v10);
                    auto v74 = (v75 + v70);
                    auto v78 = float(sum[v70]);
                    auto v77 = (v78 / v6);
                    scores[v74]=v77;
                }
            }
        }
    } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto v80 = (lane / 8u);
        auto v83 = (group.x * 8u);
        auto v84 = (lane % 8u);
        auto v81 = (v83 + v84);
        auto v85 = (v80 < uint(rows));
        if (v85) {
            auto v86 = (v81 < uint(blocks));
            if (v86) {
                auto v87 = as_type<float>(0u);
                auto v88 = 0u;
                #pragma clang loop unroll(full)
                for (; v88 < 4u; v88 += 1u) {
                    auto v90 = v87;
                    auto v96 = (v88 * uint(rows));
                    auto v95 = (v96 + v80);
                    auto v94 = (v95 * 8u);
                    auto v97 = (lane % 8u);
                    auto v93 = (v94 + v97);
                    auto v92 = float(dot[v93]);
                    auto v91 = max(v92, 0.f);
                    v87 = (v90 + v91);
                }
                auto v99 = (v80 * uint(blocks));
                auto v98 = (v99 + v81);
                auto v100 = (v87 / v6);
                scores[v98]=v100;
            }
        }
    }
}
kernel void local_topk(device const float* scores, device const uint& start, device const uint& capacity, device const uint& tile, device float* candidates, device uint* ids, uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]]){
constexpr uint take=512;
#define SCORE_BITS(x) as_type<uint>(abs(x))
uint row=group.y,tx=group.x,tiles=grid.x;
constexpr uint local_pass=1,merge_pass=0;
auto base=scores;
#define EMIT(slot,id) {candidates[dst+(slot)]=base[id];ids[dst+(slot)]=first+(id);}
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void merge_topk(device const float* candidates, device const uint* ids, device const uint& start, device const uint& capacity, device const uint& tile, device uint* selected, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]){
constexpr uint take=512;
#define SCORE_BITS(x) as_type<uint>(abs(x))
constexpr uint tx=0,tiles=1,local_pass=0,merge_pass=1;
auto base=candidates;
#define EMIT(slot,id) selected[dst+(slot)]=ids[first+(id)]
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void choose_partition(device const float* scores, device const int& start, device const uint& capacity, device uint* selected, uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
constexpr uint take=512;
#define SCORE_BITS(x) as_type<uint>(abs(x))
uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
constexpr uint tx=0,tiles=1,tile=1,local_pass=0,merge_pass=0;
auto base=scores;
#define EMIT(slot,id) selected[dst+(slot)]=(id)
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void partition_index(device const uint* selected, device const uint& start, device const uint& buckets, device const uint& words, device uint* index, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]){
threadgroup atomic_uint bits[2048],counts[4];
    auto v11 = (lane < 4u);
    if (v11) {
        atomic_store_explicit(counts+lane,0u,memory_order_relaxed);
    }
    auto v13 = (start + row);
    auto v5 = (v13 + 1u);
    auto v6 = lane;
    while (true) {
        auto v15 = v6;
        auto v16 = (buckets * words);
        auto v14 = (v15 < v16);
        if (v14) {
            atomic_store_explicit(bits+v6,0u,memory_order_relaxed);
            v6 = (v6 + 256u);
        } else {
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v7 = 512u;
    auto v20 = (v5 % 4u);
    auto v19 = (v20 != 0u);
    if (v19) {
        v7 = 513u;
    }
    v6 = lane;
    for (; v6 < v7; v6 += 256u) {
        auto v22 = (v5 / 4u);
        auto v24 = (v6 < 512u);
        if (v24) {
            auto v27 = (row * 512u);
            auto v26 = (v27 + v6);
            auto v25 = selected[v26];
            v22 = v25;
        }
        auto v23 = (v22 / buckets);
        auto v30 = (v22 % buckets);
        auto v29 = (v30 * words);
        auto v31 = (v23 / 32u);
        auto v28 = (v29 + v31);
        auto v33 = (v23 % 32u);
        auto v32 = (1u << v33);
        atomic_fetch_or_explicit(bits+v28,v32,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v8 = 0u;
    auto v9 = 0u;
    auto v10 = 0u;
    auto v36 = (lane < buckets);
    if (v36) {
        v6 = (lane * words);
        while (true) {
            auto v38 = v6;
            auto v40 = (lane + 1u);
            auto v39 = (v40 * words);
            auto v37 = (v38 < v39);
            if (v37) {
                auto v41 = v8;
                auto v43 = atomic_load_explicit(bits+v6,memory_order_relaxed);
                auto v42 = popcount(v43);
                v8 = (v41 + v42);
                v6 = (v6 + 1u);
            } else {
                break;
            }
        }
        auto v45 = (v8 * buckets);
        auto v44 = (v45 <= 512u);
        if (v44) {
            v9 = 1u;
            auto v46 = (v8 == 0u);
            if (v46) {
                v9 = 2u;
            }
        }
        auto v47 = atomic_fetch_add_explicit(counts+v9,1u,memory_order_relaxed);
        v10 = v47;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v49 = (lane < buckets);
    if (v49) {
        v6 = 0u;
        for (; v6 < v9; v6 += 1u) {
            auto v55 = v10;
            auto v56 = atomic_load_explicit(counts+v6,memory_order_relaxed);
            v10 = (v55 + v56);
        }
        auto v50 = atomic_fetch_add_explicit(counts+3u,v8,memory_order_relaxed);
        auto v57 = (buckets + 257u);
        auto v51 = (row * v57);
        auto v58 = (v51 + v10);
        auto v61 = (v50 << 8u);
        auto v60 = (lane | v61);
        auto v62 = (v8 << 18u);
        auto v59 = (v60 | v62);
        index[v58]=v59;
        auto v65 = (v51 + buckets);
        auto v64 = (v65 * 2u);
        auto v52 = (v64 + v50);
        auto v53 = 0u;
        for (; v53 < words; v53 += 1u) {
            auto v69 = (lane * words);
            auto v68 = (v69 + v53);
            auto v67 = atomic_load_explicit(bits+v68,memory_order_relaxed);
            while (true) {
                auto v70 = (v67 != 0u);
                if (v70) {
                    auto v71 = v52;
                    auto v75 = (32u * v53);
                    auto v76 = ctz(v67);
                    auto v74 = (v75 + v76);
                    auto v73 = (buckets * v74);
                    auto v72 = (lane + v73);
                    reinterpret_cast<device ushort*>(index)[v71]=ushort(v72);
                    v52 = (v52 + 1u);
                    auto v78 = v67;
                    auto v79 = (v67 - 1u);
                    v67 = (v78 & v79);
                } else {
                    break;
                }
            }
        }
    }
}
kernel void router_gemv(device const half* x, device const half* weights, device half* y, uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]){
float acc[4]={};
    auto v7 = (group.x * 16u);
    auto v8 = (simd * 4u);
    auto v4 = (v7 + v8);
    auto v5 = (lane * 4u);
    for (; v5 < 2048u; v5 += 128u) {
        auto v10 = 0u;
        #pragma clang loop unroll(full)
        for (; v10 < 4u; v10 += 1u) {
            auto v16 = (group.y * 2048u);
            auto v15 = (v16 + v5);
            auto v14 = (v15 + v10);
            auto v12 = float(x[v14]);
            auto v13 = 0u;
            #pragma clang loop unroll(full)
            for (; v13 < 4u; v13 += 1u) {
                auto v22 = (v4 + v13);
                auto v21 = (v22 * 2048u);
                auto v20 = (v21 + v5);
                auto v19 = (v20 + v10);
                auto v18 = float(weights[v19]);
                auto v23 = v13;
                auto v25 = acc[v13];
                auto v24 = metal::fma(v12, v18, v25);
                acc[v23]=v24;
            }
        }
    }
    auto v6 = 0u;
    #pragma clang loop unroll(full)
    for (; v6 < 4u; v6 += 1u) {
        auto v28 = acc[v6];
        auto v29 = 16u;
        for (; v29 > 0u; v29 /= 2u) {
            auto v31 = v28;
            auto v32 = simd_shuffle_down(v28,v29);
            v28 = (v31 + v32);
        }
        auto v33 = (lane == 0u);
        if (v33) {
            auto v36 = (group.y * 256u);
            auto v35 = (v36 + v4);
            auto v34 = (v35 + v6);
            y[v34] = half(v28);
        }
    }
}
kernel void prompt_router(device const half* x, device const half* w, device const uint& n, device half* y, uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint p [[simdgroup_index_in_threadgroup]]){
threadgroup float2 partials[512];
simdgroup_float8x8 a,b;
auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto v10 = (lane / 16u);
    auto v9 = (v10 * 4u);
    auto v12 = (lane / 2u);
    auto v11 = (v12 % 4u);
    auto v8 = (v9 + v11);
    auto v13 = (tile.y * 8u);
    auto v5 = (v8 + v13);
    auto v15 = (lane / 2u);
    auto v14 = (v15 & 4u);
    auto v17 = (lane % 2u);
    auto v16 = (2u * v17);
    auto v6 = (v14 + v16);
    auto v7 = (p * 128u);
    while (true) {
        auto v19 = v7;
        auto v21 = (p + 1u);
        auto v20 = (v21 * 128u);
        auto v18 = (v19 < v20);
        if (v18) {
            auto v22 = 0u;
            #pragma clang loop unroll(full)
            for (; v22 < 2u; v22 += 1u) {
                auto v24 = as_type<float>(0u);
                auto v25 = (v5 < n);
                if (v25) {
                    auto v30 = (v5 * 2048u);
                    auto v29 = (v30 + v7);
                    auto v28 = (v29 + v6);
                    auto v27 = (v28 + v22);
                    auto v26 = float(x[v27]);
                    v24 = v26;
                }
                a.thread_elements()[v22]=v24;
                auto v32 = v22;
                auto v38 = (tile.x * 8u);
                auto v37 = (v38 + v6);
                auto v36 = (v37 + v22);
                auto v35 = (v36 * 2048u);
                auto v34 = (v35 + v7);
                auto v39 = (v5 % 8u);
                auto v33 = (v34 + v39);
                b.thread_elements()[v32]=float(w[v33]);
            }
            simdgroup_multiply_accumulate(acc,a,b,acc);
            v7 = (v7 + 8u);
        } else {
            break;
        }
    }
    auto v43 = (p * 32u);
    auto v42 = (v43 + lane);
    partials[v42]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v46 = (p == 0u);
    if (v46) {
        auto v47 = (v5 < n);
        if (v47) {
            auto v48 = 0u;
            #pragma clang loop unroll(full)
            for (; v48 < 2u; v48 += 1u) {
                auto v50 = as_type<float>(0u);
                auto v51 = 0u;
                #pragma clang loop unroll(full)
                for (; v51 < 16u; v51 += 1u) {
                    auto v53 = v50;
                    auto v56 = (v51 * 32u);
                    auto v55 = (v56 + lane);
                    auto v54 = partials[v55][v48];
                    v50 = (v53 + v54);
                }
                auto v60 = (v5 * 256u);
                auto v61 = (tile.x * 8u);
                auto v59 = (v60 + v61);
                auto v58 = (v59 + v6);
                auto v57 = (v58 + v48);
                y[v57] = half(v50);
            }
        }
    }
}
kernel void pack_draft(device const uchar* weights, device const half* scales, device uchar* packed, device half* scaled, uint i [[thread_position_in_grid]]){

    auto v1 = 0u;
    auto v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 2u; v2 += 1u) {
        auto v7 = (6u * i);
        auto v8 = (3u * v2);
        auto v4 = (v7 + v8);
        auto v10 = uint(weights[v4]);
        auto v13 = (v4 + 1u);
        auto v12 = uint(weights[v13]);
        auto v11 = (v12 << 8u);
        auto v9 = (v10 | v11);
        auto v16 = (v4 + 2u);
        auto v15 = uint(weights[v16]);
        auto v14 = (v15 << 16u);
        auto v5 = (v9 | v14);
        auto v6 = 0u;
        #pragma clang loop unroll(full)
        for (; v6 < 4u; v6 += 1u) {
            auto v20 = (6u * v6);
            auto v19 = (v5 >> v20);
            auto v18 = (v19 & 63u);
            auto v21 = v1;
            auto v24 = (v18 + 4u);
            auto v23 = (v24 / 9u);
            auto v26 = (v2 * 12u);
            auto v27 = (v6 * 3u);
            auto v25 = (v26 + v27);
            auto v22 = (v23 << v25);
            v1 = (v21 | v22);
        }
    }
    auto v28 = (i * 3u);
    auto v29 = (v1 & 255u);
    packed[v28]=uchar(v29);
    auto v32 = (i * 3u);
    auto v31 = (v32 + 1u);
    auto v34 = (v1 >> 8u);
    auto v33 = (v34 & 255u);
    packed[v31]=uchar(v33);
    auto v37 = (i * 3u);
    auto v36 = (v37 + 2u);
    auto v38 = (v1 >> 16u);
    packed[v36]=uchar(v38);
    auto v41 = (i % 8u);
    auto v40 = (v41 == 0u);
    if (v40) {
        auto v42 = (i / 8u);
        scaled[v42]=half(float(scales[v42])*as_type<float>(1091567616u));
    }
}
kernel void coarse_local(device const half* scores, device half* candidates, device uint* ids, uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]]){
constexpr uint take=64,capacity=248320*4,start=capacity-1,tile=248320/64;
#define SCORE_BITS(x) (as_type<uint>(float(x)) ^ (float(x)<0.0f ? 0xffffffffu : 0x80000000u))
uint row=group.y,tx=group.x,tiles=grid.x;
constexpr uint local_pass=1,merge_pass=0;
auto base=scores;
#define EMIT(slot,id) {candidates[dst+(slot)]=base[id];ids[dst+(slot)]=first+(id);}
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void coarse_merge(device const half* candidates, device const uint* ids, device int* selected, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]){
constexpr uint take=64,capacity=248320*4,start=capacity-1,tile=248320/64;
#define SCORE_BITS(x) (as_type<uint>(float(x)) ^ (float(x)<0.0f ? 0xffffffffu : 0x80000000u))
constexpr uint tx=0,tiles=1,local_pass=0,merge_pass=1;
auto base=candidates;
if(lane==0){selected[0]=0;selected[1]=take;}
#define EMIT(slot,id) selected[2+dst+(slot)]=ids[first+(id)]
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v21 = (uint(start) + row);
    auto v20 = (v21 + 1u);
    auto v10 = (v20 / 4u);
    auto v11 = v10;
    auto v22 = (capacity / 4u);
    auto v12 = (row * v22);
    auto v13 = (row * take);
    auto v14 = 0u;
    auto v23 = (local_pass != 0u);
    if (v23) {
        v14 = (tx * tile);
        auto v24 = (v14 >= v10);
        if (v24) {
            return;
        }
        v11 = (v10 - v14);
        auto v25 = (v11 > tile);
        if (v25) {
            v11 = tile;
        }
        auto v27 = (row * tiles);
        auto v26 = (v27 + tx);
        v13 = (v26 * take);
        v12 = (v12 + v14);
    }
    auto v28 = (merge_pass != 0u);
    if (v28) {
        auto v29 = (v10 % tile);
        auto v30 = (v29 > take);
        if (v30) {
            v29 = take;
        }
        auto v32 = (v10 / tile);
        auto v31 = (v32 * take);
        v11 = (v31 + v29);
        auto v37 = (capacity / 4u);
        auto v36 = (v37 + tile);
        auto v35 = (v36 - 1u);
        auto v34 = (v35 / tile);
        auto v33 = (row * v34);
        v12 = (v33 * take);
        auto v38 = v12;
        v14 = v38;
    }
    base+=v12,dst=v13,first=v14;
    auto v41 = v11;
    auto v42 = (take + local_pass);
    auto v40 = (v41 < v42);
    if (v40) {
        auto v43 = take;
        auto v45 = (local_pass != 0u);
        if (v45) {
            auto v46 = v11;
            v43 = v46;
        }
        auto v44 = lane;
        for (; v44 < v43; v44 += 256u) {
            EMIT(v44,v44);
        }
        return;
    }
    auto v49 = (lane == 0u);
    if (v49) {
        cutoff=0u,needed=take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = 0u;
    auto v16 = 32u;
    while (v16 > 0u) {
        v16 = (v16 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = lane;
        for (; v53 < v11; v53 += 256u) {
            auto v61 = SCORE_BITS(base[v53]);
            auto v63 = (v61 & v15);
            auto v64 = uint(cutoff);
            auto v62 = (v63 == v64);
            if (v62) {
                auto v66 = (v61 >> v16);
                auto v65 = (v66 & 255u);
                atomic_fetch_add_explicit(histogram+v65,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v69 = (255u - lane);
        auto v54 = atomic_load_explicit(histogram+v69,memory_order_relaxed);
        auto v55 = simd_prefix_exclusive_sum(v54);
        auto v71 = (lane % 32u);
        auto v70 = (v71 == 31u);
        if (v70) {
            auto v72 = (lane / 32u);
            auto v73 = (v55 + v54);
            counts[v72]=uint2(v73,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v56 = 0u;
        while (true) {
            auto v77 = v56;
            auto v78 = (lane / 32u);
            auto v76 = (v77 < v78);
            if (v76) {
                auto v79 = v55;
                auto v80 = counts[v56].x;
                v55 = (v79 + v80);
                v56 = (v56 + 1u);
            } else {
                break;
            }
        }
        auto v57 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v82 = (v55 < v57);
        if (v82) {
            auto v84 = (v55 + v54);
            auto v83 = (v57 <= v84);
            if (v83) {
                auto v86 = uint(cutoff);
                auto v88 = (255u - lane);
                auto v87 = (v88 << v16);
                auto v85 = (v86 | v87);
                auto v89 = (v57 - v55);
                cutoff=v85,needed=v89;
            }
        }
        auto v91 = v15;
        auto v92 = (255u << v16);
        v15 = (v91 | v92);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v17 = 0u;
    auto v18 = 0u;
    auto v19 = 0u;
    for (; v19 < v11; v19 += 256u) {
        auto v102 = (v11 - 1u);
        auto v101 = (v102 - v19);
        auto v95 = (v101 - lane);
        auto v96 = 0u;
        auto v97 = 0u;
        auto v103 = (v95 < v11);
        if (v103) {
            auto v104 = SCORE_BITS(base[v95]);
            auto v106 = uint(cutoff);
            auto v105 = (v104 > v106);
            if (v105) {
                v96 = 1u;
            }
            auto v108 = uint(cutoff);
            auto v107 = (v104 == v108);
            if (v107) {
                v97 = 1u;
            }
        }
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v99 = simd_prefix_exclusive_sum(v97);
        auto v110 = (lane % 32u);
        auto v109 = (v110 == 31u);
        if (v109) {
            auto v111 = (lane / 32u);
            auto v112 = (v98 + v96);
            auto v113 = (v99 + v97);
            counts[v111]=uint2(v112,v113);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98 = (v98 + v17);
        v99 = (v99 + v18);
        auto v100 = 0u;
        #pragma clang loop unroll(full)
        for (; v100 < 8u; v100 += 1u) {
            auto v118 = v100;
            auto v119 = (lane / 32u);
            auto v117 = (v118 < v119);
            if (v117) {
                auto v120 = v98;
                auto v121 = counts[v100].x;
                v98 = (v120 + v121);
                auto v122 = v99;
                auto v123 = counts[v100].y;
                v99 = (v122 + v123);
            }
            auto v124 = v17;
            auto v125 = counts[v100].x;
            v17 = (v124 + v125);
            auto v126 = v18;
            auto v127 = counts[v100].y;
            v18 = (v126 + v127);
        }
        auto v128 = (v96 != 0u);
        if (v128) {
            auto v130 = (take - 1u);
            auto v129 = (v130 - v98);
            EMIT(v129,v95);
        }
        auto v132 = (v97 != 0u);
        if (v132) {
            auto v134 = v99;
            auto v135 = uint(needed);
            auto v133 = (v134 < v135);
            if (v133) {
                auto v138 = uint(needed);
                auto v137 = (v138 - 1u);
                auto v136 = (v137 - v99);
                EMIT(v136,v95);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef EMIT
#undef SCORE_BITS
}
kernel void verify_tokens(device const uint* pairs, device const int* tokens, device uint* ids, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]){
threadgroup uint winners[8];
    auto v2 = as_type<float>(pairs[2*(lane)+1]);
    auto v3 = simd_max(v2);
    auto v4 = 4294967295u;
    auto v6 = (v2 == v3);
    if (v6) {
        auto v7 = pairs[2*(lane)];
        v4 = v7;
    }
    auto v5 = simd_min(v4);
    auto v9 = (lane % 32u);
    auto v8 = (v9 == 0u);
    if (v8) {
        auto v10 = (lane / 32u);
        winners[v10]=v5;
        auto v12 = (lane / 32u);
        ids[v12]=v5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = (lane == 0u);
    if (v15) {
        auto v16 = 1u;
        for (; v16 < threads / 32u; v16 += 1u) {
            auto v20 = (v16 - 1u);
            auto v19 = winners[v20];
            auto v21 = uint(tokens[v16]);
            auto v18 = (v19 != v21);
            if (v18) {
                break;
            }
        }
        ids[threads / 32u]=v16;
    }
}
)msl");
    return lib;
}
inline Dispatch dmtp_conv(size_t rows){
    static auto pipeline=library().pipeline("dmtp_conv");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    auto v6 = (rows * 8u);
    step.groups={v6,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch dmtp_rope(size_t heads, size_t rows){
    static auto pipeline=library().pipeline("dmtp_rope");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={heads,rows,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch dmtp_attention(size_t rows){
    static auto pipeline=library().pipeline("dmtp_attention");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.groups={16u,rows,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch dmtp_history(size_t rows, size_t width){
    static auto pipeline=library().pipeline("dmtp_history");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    auto v7 = (width / 256u);
    auto v6 = (rows * v7);
    step.groups={v6,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch dmtp_input(){
    static auto pipeline=library().pipeline("dmtp_input");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.groups={256u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch dmtp_gate(){
    static auto pipeline=library().pipeline("dmtp_gate");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.groups={128u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch flash_capture(size_t rows){
    static auto pipeline=library().pipeline("flash_capture");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(out(0u));
    auto v7 = (rows * 40u);
    step.groups={v7,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch flash_history(size_t rows){
    static auto pipeline=library().pipeline("flash_history");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    auto v5 = (rows * 10u);
    step.groups={v5,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch flash_conv(size_t rows){
    static auto pipeline=library().pipeline("flash_conv");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(out(0u));
    auto v7 = (rows * 8u);
    step.groups={v7,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch flash_rope(size_t heads, size_t rows){
    static auto pipeline=library().pipeline("flash_rope");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={heads,rows,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch flash_attention(size_t rows){
    static auto pipeline=library().pipeline("flash_attention");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.groups={16u,rows,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch flash_project(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t columns, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(in(4u));
    auto v8 = (columns / 8u);
    step.groups={v8,rows,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch flash_local(size_t tiles, size_t rows){
    static auto pipeline=library().pipeline("flash_local");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(tmp(2u));
    step.groups={tiles,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch flash_merge(size_t rows){
    static auto pipeline=library().pipeline("flash_merge");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(tmp(2u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(tmp(3u));
    step.groups={1u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch flash_select(){
    static auto pipeline=library().pipeline("flash_select");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(tmp(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(in(7u));
    step.bindings.push_back(in(8u));
    step.bindings.push_back(in(9u));
    step.bindings.push_back(out(0u));
    step.groups={1u,1u,1u}; step.threads={512u,1u,1u};
    return step;
}
inline void write_cache(auto& encoder, MTL::ComputePipelineState* kernel, const A& old, const A& values, A& result, const A& start, int count, int capacity, int head_stride, int stride, const A* reuse, int value_head, int value_stride){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(old,0u);
    encoder.set_input_array(values,1u);
    encoder.set_output_array(result,2u);
    encoder.set_input_array(start,3u);
    encoder.set_bytes(count,4u);
    encoder.set_bytes(capacity,5u);
    encoder.set_bytes(head_stride,6u);
    encoder.set_bytes(stride,7u);
    if(reuse) encoder.set_input_array(*reuse,8u); else encoder.set_bytes(0,8u);
    encoder.set_bytes(value_head,9u);
    encoder.set_bytes(value_stride,10u);
}
inline void write_index(auto& encoder, MTL::ComputePipelineState* kernel, const A& old, const A& values, A& result, const A& start, int count, int stride, int reuse, int capacity, const A& scale, const A& frequency, int transform){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(old,0u);
    encoder.set_input_array(values,1u);
    encoder.set_output_array(result,2u);
    encoder.set_input_array(start,3u);
    encoder.set_bytes(count,4u);
    encoder.set_bytes(stride,5u);
    encoder.set_bytes(reuse,6u);
    encoder.set_bytes(capacity,7u);
    encoder.set_input_array(scale,8u);
    encoder.set_input_array(frequency,9u);
    encoder.set_bytes(transform,10u);
}
inline void indexed_attention(auto& encoder, MTL::ComputePipelineState* kernel, const A& q, const A& k, const A& v, const A& index, const auto& layout, A& result, size_t rows){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q,0u);
    encoder.set_input_array(k,1u);
    encoder.set_input_array(v,2u);
    encoder.set_input_array(index,3u);
    encoder.set_bytes(layout,4u);
    encoder.set_output_array(result,5u);
    encoder.dispatch_threadgroups({rows,2u,1u},{128u,1u,1u});
}
inline void scan_attention(auto& encoder, MTL::ComputePipelineState* kernel, const A& q, const A& k, const A& v, const A& mask, const auto& layout, MTL::Buffer* scratch, size_t stats, const A& start){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q,0u);
    encoder.set_input_array(k,1u);
    encoder.set_input_array(v,2u);
    encoder.set_input_array(mask,3u);
    encoder.set_bytes(layout,4u);
    encoder.set_buffer(scratch,5u,0);
    encoder.set_buffer(scratch,6u,stats);
    encoder.set_input_array(start,8u);
}
inline void merge_attention(auto& encoder, MTL::ComputePipelineState* kernel, const A& q, const A& k, const A& v, const A& mask, const auto& layout, MTL::Buffer* scratch, size_t stats, A& result, const A& start){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q,0u);
    encoder.set_input_array(k,1u);
    encoder.set_input_array(v,2u);
    encoder.set_input_array(mask,3u);
    encoder.set_bytes(layout,4u);
    encoder.set_buffer(scratch,5u,0);
    encoder.set_buffer(scratch,6u,stats);
    encoder.set_output_array(result,7u);
    encoder.set_input_array(start,8u);
}
inline void direct_attention(auto& encoder, MTL::ComputePipelineState* kernel, const A& q, const A& k, const A& v, const A& mask, const auto& layout, A& result, const A& start){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q,0u);
    encoder.set_input_array(k,1u);
    encoder.set_input_array(v,2u);
    encoder.set_input_array(mask,3u);
    encoder.set_bytes(layout,4u);
    encoder.set_input_array(q,5u);
    encoder.set_input_array(q,6u);
    encoder.set_output_array(result,7u);
    encoder.set_input_array(start,8u);
}
inline void split_prompt(auto& encoder, MTL::ComputePipelineState* kernel, const A& q, const A& k, const A& v, const auto& layout, MTL::Buffer* scratch, size_t stats, size_t parts){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q,0u);
    encoder.set_input_array(k,1u);
    encoder.set_input_array(v,2u);
    encoder.set_bytes(layout,3u);
    encoder.set_buffer(scratch,4u,0);
    encoder.set_buffer(scratch,5u,stats);
    encoder.dispatch_threadgroups({parts,4u,1u},{256u,1u,1u});
}
inline void merge_prompt(auto& encoder, MTL::ComputePipelineState* kernel, MTL::Buffer* scratch, size_t stats, const auto& layout, A& result, size_t rows){
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_buffer(scratch,0u,0);
    encoder.set_buffer(scratch,1u,stats);
    encoder.set_bytes(layout,2u);
    encoder.set_output_array(result,3u);
    auto v5 = (rows * 16u);
    encoder.dispatch_threadgroups({v5,1u,1u},{32u,1u,1u});
}
inline Dispatch ane_scale(size_t rows){
    static auto pipeline=library().pipeline("ane_scale");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch normalized_embedding(){
    static auto pipeline=library().pipeline("normalized_embedding");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(out(0u));
    step.groups={1u,1u,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch label_probabilities(){
    static auto pipeline=library().pipeline("label_probabilities");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={1u,1u,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch expand_ple(size_t rows){
    static auto pipeline=library().pipeline("expand_ple");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    auto v6 = (rows * 8u);
    step.groups={v6,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch hc_activate(size_t elements){
    static auto pipeline=library().pipeline("hc_activate");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(out(0u));
    auto v3 = (elements / 256u);
    step.groups={v3,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch hc_mix(size_t rows){
    static auto pipeline=library().pipeline("hc_mix");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={8u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch hc_final(size_t rows){
    static auto pipeline=library().pipeline("hc_final");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.groups={8u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch hc_residual(size_t elements){
    static auto pipeline=library().pipeline("hc_residual");
    Dispatch step{pipeline,{},{},{}};
    auto v1 = (elements / 8192u);
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    auto v6 = (v1 * 32u);
    step.groups={v6,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch hc_chunk(size_t rows, size_t part){
    static auto pipeline=library().pipeline("hc_chunk");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(part));
    step.bindings.push_back(in(1u));
    auto v5 = (part + 1u);
    step.bindings.push_back(in(v5));
    step.bindings.push_back(out(0u));
    auto v8 = (rows * 32u);
    step.groups={v8,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch hc_group(size_t rows, size_t fused){
    static auto pipeline=library().pipeline("hc_group");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(fused));
    auto v3 = (fused + 1u);
    step.bindings.push_back(in(v3));
    auto v5 = (fused == 1u);
    if (v5) {
        step.bindings.push_back(tmp(0u));
    } else {
        step.bindings.push_back(out(0u));
    }
    auto v8 = (rows * 4u);
    step.groups={v8,1u,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch hc_group_float(size_t rows){
    static auto pipeline=library().pipeline("hc_group_float");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    auto v4 = (rows * 4u);
    step.groups={v4,1u,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch ple_gate(size_t rows){
    static auto pipeline=library().pipeline("ple_gate");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(out(0u));
    step.groups={4u,rows,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch ple_temporal(size_t rows, size_t fused){
    static auto pipeline=library().pipeline("ple_temporal");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    auto v4 = (fused == 1u);
    if (v4) {
        step.bindings.push_back(tmp(0u));
    } else {
        step.bindings.push_back(in(2u));
    }
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={32u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch draft_norm(size_t rows, size_t lanes, size_t input){
    static auto pipeline=library().pipeline("draft_norm");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(input));
    step.bindings.push_back(in(0u));
    auto v5 = (input + 1u);
    step.bindings.push_back(in(v5));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch draft_norm_float(size_t rows, size_t lanes, size_t input){
    static auto pipeline=library().pipeline("draft_norm_float");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(input));
    step.bindings.push_back(in(0u));
    auto v5 = (input + 1u);
    step.bindings.push_back(in(v5));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch draft_confidence(){
    static auto pipeline=library().pipeline("draft_confidence");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.groups={1u,1u,1u}; step.threads={1024u,1u,1u};
    return step;
}
inline Dispatch draft_add(size_t rows){
    static auto pipeline=library().pipeline("draft_add");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    auto v4 = (rows * 32u);
    step.groups={v4,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch route_permutation(){
    static auto pipeline=library().pipeline("route_permutation");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.bindings.push_back(out(2u));
    step.groups={1u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch route_blocks(){
    static auto pipeline=library().pipeline("route_blocks");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.bindings.push_back(out(2u));
    step.bindings.push_back(out(3u));
    step.groups={1u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch prepare_prompt(size_t rows){
    static auto pipeline=library().pipeline("prepare_prompt");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(in(7u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.bindings.push_back(out(2u));
    step.bindings.push_back(out(3u));
    step.bindings.push_back(out(4u));
    step.bindings.push_back(out(5u));
    auto v16 = (rows + 7u);
    auto v15 = (v16 / 8u);
    step.groups={1u,v15,64u}; step.threads={32u,8u,1u};
    return step;
}
inline Dispatch prepare(size_t rows, size_t save){
    static auto pipeline=library().pipeline("prepare");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(tmp(0u));
    auto v10 = (save == 1u);
    if (v10) {
        step.bindings.push_back(out(3u));
    } else {
        step.bindings.push_back(tmp(1u));
    }
    step.bindings.push_back(tmp(2u));
    step.bindings.push_back(out(0u));
    auto v15 = (save == 1u);
    if (v15) {
        step.bindings.push_back(out(5u));
    } else {
        step.bindings.push_back(tmp(4u));
    }
    step.bindings.push_back(tmp(5u));
    step.groups={1u,1u,64u}; step.threads={32u,rows,1u};
    return step;
}
inline Dispatch gdn_gate(size_t rows){
    static auto pipeline=Library(gdn_gate_source).pipeline("gdn_gate");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={1u,2u,rows}; step.threads={32u,16u,1u};
    return step;
}
inline Dispatch gdn_update(){
    static auto pipeline=Library(gdn_update_source).pipeline("gdn_update");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(in(7u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={1u,32u,32u}; step.threads={32u,4u,1u};
    return step;
}
inline Dispatch accepted_history(){
    static auto pipeline=Library(accepted_history_source).pipeline("accepted_history");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={24u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch recover_state(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.groups={2048u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch recurrent_gate(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(3u));
    step.bindings.push_back(in(8u));
    step.bindings.push_back(in(9u));
    step.bindings.push_back(out(2u));
    step.groups={1u,2u,rows}; step.threads={32u,16u,1u};
    return step;
}
inline Dispatch prompt_delta(){
    static auto pipeline=Library(prompt_delta_source).pipeline("prompt_delta");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={1u,4u,32u}; step.threads={32u,4u,1u};
    return step;
}
inline Dispatch rotate_heads(size_t rows, size_t columns, size_t lanes){
    static auto pipeline=Library(rotate_heads_source).pipeline("rotate_heads");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.groups={rows,columns,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch gate_heads(size_t rows){
    static auto pipeline=Library(gate_heads_source).pipeline("gate_heads");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.groups={16u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch kv_pack(size_t rows){
    static auto pipeline=Library(kv_pack_source).pipeline("kv_pack");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(out(0u));
    auto v3 = (rows * 2u);
    step.groups={v3,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch fused_prompt(){
    static auto pipeline=library().pipeline("fused_prompt");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={64u,16u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch prompt_prob(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    auto v5 = (rows * 16u);
    step.groups={v5,1u,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch choose_blocks(size_t rows){
    static auto pipeline=library().pipeline("choose_blocks");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={1u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch order_blocks(size_t rows){
    static auto pipeline=library().pipeline("order_blocks");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch causal_mask(size_t rows){
    static auto pipeline=library().pipeline("causal_mask");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={1u,rows,1u}; step.threads={512u,1u,1u};
    return step;
}
inline Dispatch pool_keys(size_t rows){
    static auto pipeline=library().pipeline("pool_keys");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={128u,1u,1u};
    return step;
}
inline Dispatch prompt_score(size_t rows, size_t columns){
    static auto pipeline=library().pipeline("prompt_score");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    auto v8 = (columns + 7u);
    auto v7 = (v8 / 8u);
    auto v10 = (rows + 7u);
    auto v9 = (v10 / 8u);
    step.groups={v7,v9,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch index_score(size_t columns){
    static auto pipeline=library().pipeline("index_score");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    auto v7 = (columns + 7u);
    auto v6 = (v7 / 8u);
    step.groups={v6,1u,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch local_topk(size_t rows, size_t columns){
    static auto pipeline=library().pipeline("local_topk");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(tmp(2u));
    step.groups={columns,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch merge_topk(size_t rows){
    static auto pipeline=library().pipeline("merge_topk");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(tmp(2u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(tmp(0u));
    step.groups={rows,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch choose_partition(size_t rows){
    static auto pipeline=library().pipeline("choose_partition");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(tmp(0u));
    step.groups={1u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch partition_index(size_t rows){
    static auto pipeline=library().pipeline("partition_index");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch top_mask(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.groups={1u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch gdn_inputs8(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.bindings.push_back(out(2u));
    step.bindings.push_back(out(3u));
    step.groups={columns,rows,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch select_eight(size_t rows){
    static auto pipeline=Library(select_eight_source).pipeline("select_eight");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={1u,rows,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch router_gemv(size_t rows){
    static auto pipeline=library().pipeline("router_gemv");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.groups={16u,rows,1u}; step.threads={128u,1u,1u};
    return step;
}
inline Dispatch prompt_router(size_t rows, size_t columns, size_t lanes){
    static auto pipeline=library().pipeline("prompt_router");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={columns,rows,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch expert_select(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(19u));
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(tmp(1u));
    step.groups={1u,rows,1u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch expert_gate(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(in(7u));
    step.bindings.push_back(in(8u));
    step.bindings.push_back(in(9u));
    step.bindings.push_back(in(10u));
    step.bindings.push_back(in(11u));
    step.bindings.push_back(in(12u));
    step.bindings.push_back(tmp(2u));
    step.groups={1u,rows,1u}; step.threads={32u,2u,1u};
    return step;
}
inline Dispatch top_token(size_t rows){
    static auto pipeline=Library(top_token_source).pipeline("top_token");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={1024u,1u,1u};
    return step;
}
inline Dispatch pack_draft(size_t rows){
    static auto pipeline=library().pipeline("pack_draft");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={rows,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch coarse_project(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(tmp(0u));
    auto v6 = (columns / 8u);
    step.groups={v6,1u,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch coarse_local(){
    static auto pipeline=library().pipeline("coarse_local");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(tmp(2u));
    step.groups={64u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch coarse_merge(){
    static auto pipeline=library().pipeline("coarse_merge");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(tmp(2u));
    step.bindings.push_back(out(0u));
    step.groups={1u,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch draft_project(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(in(4u));
    auto v7 = (columns / 8u);
    step.groups={v7,1u,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch draft_top(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.bindings.push_back(in(4u));
    step.groups={1u,1u,1u}; step.threads={1024u,1u,1u};
    return step;
}
inline Dispatch mix_down(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t inject, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    auto v4 = (inject == 1u);
    if (v4) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(in(4u));
        step.bindings.push_back(tmp(0u));
        step.bindings.push_back(tmp(1u));
        step.bindings.push_back(in(8u));
        step.bindings.push_back(in(9u));
        step.bindings.push_back(in(10u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(in(4u));
        step.bindings.push_back(tmp(0u));
        step.bindings.push_back(tmp(1u));
    }
    step.groups={1u,columns,rows}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch mix_up(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t inject, size_t head, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(tmp(1u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(in(7u));
    auto v10 = (head == 1u);
    if (v10) {
        step.bindings.push_back(tmp(2u));
    } else {
        step.bindings.push_back(out(0u));
    }
    auto v13 = (inject == 1u);
    if (v13) {
        step.bindings.push_back(out(1u));
    }
    step.groups={1u,columns,rows}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch verify_tokens(size_t rows){
    static auto pipeline=library().pipeline("verify_tokens");
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(4u));
    step.bindings.push_back(in(11u));
    step.bindings.push_back(out(0u));
    auto v4 = (rows * 32u);
    step.groups={1u,1u,1u}; step.threads={v4,1u,1u};
    return step;
}
inline Dispatch head_top(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t parts){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(3u));
    auto v3 = (parts == 1u);
    if (v3) {
        step.bindings.push_back(out(0u));
    } else {
        step.bindings.push_back(tmp(4u));
    }
    step.groups={rows,parts,1u}; step.threads={1024u,1u,1u};
    return step;
}
inline Dispatch prompt_matrix(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(out(0u));
    auto v9 = (columns / 8u);
    auto v11 = (rows + 7u);
    auto v10 = (v11 / 8u);
    step.groups={v9,v10,1u}; step.threads={128u,1u,1u};
    return step;
}
inline Dispatch expert_rows(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(out(0u));
    auto v9 = (columns / 8u);
    step.groups={v9,rows,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch expert_matrix(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(in(4u));
    step.bindings.push_back(in(5u));
    step.bindings.push_back(in(6u));
    step.bindings.push_back(in(7u));
    step.bindings.push_back(out(0u));
    step.groups={columns,rows,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch recurrent_update(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t save){
    Dispatch step{pipeline,{},{},{}};
    auto v1 = (save == 1u);
    if (v1) {
        step.bindings.push_back(tmp(0u));
        step.bindings.push_back(out(3u));
        step.bindings.push_back(tmp(2u));
        step.bindings.push_back(out(5u));
        step.bindings.push_back(tmp(5u));
        step.bindings.push_back(in(7u));
        step.bindings.push_back(tmp(3u));
        step.bindings.push_back(out(1u));
        step.bindings.push_back(out(4u));
    } else {
        step.bindings.push_back(tmp(0u));
        step.bindings.push_back(tmp(1u));
        step.bindings.push_back(tmp(2u));
        step.bindings.push_back(tmp(4u));
        step.bindings.push_back(tmp(5u));
        step.bindings.push_back(in(7u));
        step.bindings.push_back(tmp(3u));
        step.bindings.push_back(out(1u));
    }
    step.groups={1u,32u,32u}; step.threads={32u,4u,1u};
    return step;
}
inline Dispatch expert_down(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t inject, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    auto v2 = (inject == 1u);
    if (v2) {
        step.bindings.push_back(tmp(2u));
        step.bindings.push_back(in(13u));
        step.bindings.push_back(in(14u));
        step.bindings.push_back(in(15u));
        step.bindings.push_back(in(16u));
        step.bindings.push_back(in(17u));
        step.bindings.push_back(in(18u));
        step.bindings.push_back(tmp(0u));
        step.bindings.push_back(tmp(1u));
        step.bindings.push_back(out(0u));
        step.bindings.push_back(in(20u));
        step.bindings.push_back(in(21u));
    } else {
        step.bindings.push_back(tmp(2u));
        step.bindings.push_back(in(13u));
        step.bindings.push_back(in(14u));
        step.bindings.push_back(in(15u));
        step.bindings.push_back(in(16u));
        step.bindings.push_back(in(17u));
        step.bindings.push_back(in(18u));
        step.bindings.push_back(tmp(0u));
        step.bindings.push_back(tmp(1u));
        step.bindings.push_back(out(0u));
    }
    step.groups={1u,rows,1u}; step.threads={32u,9u,1u};
    return step;
}
inline Dispatch embedding(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t quantized, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    auto v2 = (quantized == 1u);
    if (v2) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(out(0u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(out(0u));
    }
    step.groups={8u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch swiglu(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t separate, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    auto v2 = (separate == 1u);
    if (v2) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(out(0u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(out(0u));
    }
    step.groups={rows,1u,1u}; step.threads={128u,1u,1u};
    return step;
}
inline Dispatch combine_routes(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t ordered, size_t rows){
    Dispatch step{pipeline,{},{},{}};
    auto v2 = (ordered == 1u);
    if (v2) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(in(4u));
        step.bindings.push_back(out(0u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(out(0u));
    }
    step.groups={2u,rows,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch tiled_product(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t quantized, size_t rows, size_t columns, size_t parts, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    auto v5 = (quantized == 1u);
    if (v5) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(in(4u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
    }
    auto v14 = (parts > 1u);
    if (v14) {
        step.bindings.push_back(tmp(0u));
    } else {
        step.bindings.push_back(out(0u));
    }
    step.groups={columns,rows,parts}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch prompt_sum(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t inputs){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    auto v3 = (inputs - 1u);
    step.bindings.push_back(in(v3));
    step.bindings.push_back(out(0u));
    step.groups={rows,1u,1u}; step.threads={256u,1u,1u};
    return step;
}
inline Dispatch dense_projection(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(out(0u));
    step.groups={columns,rows,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch attention_product(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t masked, size_t rows, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    auto v3 = (masked == 1u);
    if (v3) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
        step.bindings.push_back(out(0u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(out(0u));
    }
    step.groups={columns,rows,16u}; step.threads={32u,1u,1u};
    return step;
}
inline Dispatch rms(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rotary, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    auto v4 = (rotary == 1u);
    if (v4) {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(out(0u));
        step.bindings.push_back(in(2u));
        step.bindings.push_back(in(3u));
    } else {
        step.bindings.push_back(in(0u));
        step.bindings.push_back(in(1u));
        step.bindings.push_back(out(0u));
    }
    step.groups={rows,columns,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch lora_down(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(in(4u));
    step.groups={columns,rows,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch lora_up(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns, size_t lanes){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(0u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(in(5u));
    step.groups={columns,rows,1u}; step.threads={lanes,1u,1u};
    return step;
}
inline Dispatch affine(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.groups={columns,rows,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch affine_pair(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(in(0u));
    step.bindings.push_back(in(1u));
    step.bindings.push_back(in(2u));
    step.bindings.push_back(in(3u));
    step.bindings.push_back(out(0u));
    step.bindings.push_back(out(1u));
    step.groups={columns,rows,1u}; step.threads={64u,1u,1u};
    return step;
}
inline Dispatch affine_head(const NS::SharedPtr<MTL::ComputePipelineState>& pipeline, size_t rows, size_t columns, size_t candidates){
    Dispatch step{pipeline,{},{},{}};
    step.bindings.push_back(tmp(2u));
    step.bindings.push_back(in(8u));
    step.bindings.push_back(in(9u));
    step.bindings.push_back(in(10u));
    auto v7 = (candidates == 1u);
    if (v7) {
        step.bindings.push_back(tmp(3u));
    } else {
        step.bindings.push_back(out(0u));
    }
    step.groups={columns,rows,1u}; step.threads={64u,1u,1u};
    return step;
}
}
