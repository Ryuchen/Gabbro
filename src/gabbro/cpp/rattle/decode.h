#pragma once
#include <string>
namespace rattle::msl {
inline std::string affine_rows(unsigned activate, const std::string& activation, unsigned pair, unsigned candidates, unsigned draft, const std::string& projection, unsigned inputs, unsigned outputs, unsigned group_size, unsigned bits, unsigned tile, unsigned columns){
    return R"msl(// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
#include <metal_stdlib>
#if )msl" + std::to_string(activate) + R"msl(
)msl" + activation + R"msl(
#if )msl" + std::to_string(pair) + R"msl(
#define HC_PAIR
#else
#define HC_ACTIVATE
#endif
#endif
#if )msl" + std::to_string(candidates) + R"msl(
#define TOP_SPAN columns
#endif
#if )msl" + std::to_string(draft) + R"msl(
#define DRAFT_ROWS 1
#endif
)msl" + projection + R"msl(
constant constexpr int INPUTS=)msl" + std::to_string(inputs) + R"msl(,OUTPUTS=)msl" + std::to_string(outputs) + R"msl(,GS=)msl" + std::to_string(group_size) + R"msl(,BITS=)msl" + std::to_string(bits) + R"msl(,TILE=)msl" + std::to_string(tile) + R"msl(,columns=)msl" + std::to_string(columns) + R"msl(;
#ifdef HC_PAIR
inline void store_pair(device half* activated,device half* injection,uint i,float v){


    auto v1 = (i / 260u);
    auto v2 = (i % 260u);
    auto v3 = (v2 < 256u);
    if (v3) {
        auto v5 = (v1 * 256u);
        auto v4 = (v5 + v2);
        activated[v4]=hc_epilogue(half(v));
    } else {
        auto v9 = (v1 * 4u);
        auto v8 = (v9 + v2);
        auto v7 = (v8 - 256u);
        injection[v7]=half(v);
    }

}
#endif
template<int bits,int inputs,int pack>
inline constexpr int affine_width(){


    auto v4 = uint(pack);
    auto v5 = (uint(bits) != 2u);
    if (v5) {
        auto v8 = (64u * uint(pack));
        auto v7 = (uint(inputs) % v8);
        auto v6 = (v7 == 0u);
        if (v6) {
            v4 = (2u * uint(pack));
        }
    }
    auto v3 = v4;
    return v3;

}
kernel void affine_rows(device const half* x,device const uchar* weights,
                     device const half* scales,device const half* biases,
                     device half* logits,
#ifdef HC_PAIR
                     device half* injection,
#elif defined(DRAFT_ROWS)
                     device const int* selection,
#endif
                     uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
#ifdef TOP_SPAN
    static_assert(OUTPUTS%columns==0);
    constexpr uint candidates=1;
#else
    constexpr uint candidates=0;
#endif
    constexpr int pack=hc_pack_factor<BITS>();
    constexpr int width=affine_width<BITS,INPUTS,pack>();
#ifdef HC_PAIR
#define store_projection(i,v) store_pair(logits,injection,i,v)
#elif defined(HC_ACTIVATE)
#define store_projection(i,v) logits[i]=hc_epilogue(half(v))
#else
#define store_projection(i,v) logits[i]=half(v)
#endif

uint selected[columns];
float acc[TILE][columns]={}, v[TILE][width], sum[TILE];
#ifdef DRAFT_ROWS
constexpr uint draft=1;
#define selection_at(i) uint(selection[i])
#else
constexpr uint draft=0;
#define selection_at(i) 0u
#endif
    auto v18 = (group.x * 2u);
    auto v17 = (v18 + simd);
    auto v13 = (v17 * uint(columns));
    auto v19 = (v13 >= uint(OUTPUTS));
    if (v19) {
        return;
    }
    auto v14 = 0u;
    auto v20 = (draft == 1u);
    if (v20) {
        auto v21 = selection_at(0u);
        for (; v14 < uint(columns); v14 += 1u) {
            auto v23 = (v13 + v14);
            auto v24 = (v23 >= v21);
            if (v24) {
                auto v27 = (2u + v23);
                auto v26 = (v27 - v21);
                auto v25 = selection_at(v26);
                v23 = v25;
            }
            selected[v14]=v23;
        }
    }
    auto v15 = (lane * width);
    while (v15 < uint(INPUTS)) {
        auto v30 = 0u;
        #pragma clang loop unroll(full)
        for (; v30 < uint(TILE); v30 += 1u) {
            auto v33 = v30;
            auto v37 = (group.y * uint(TILE));
            auto v36 = (v37 + v30);
            auto v35 = (v36 * uint(INPUTS));
            auto v34 = (v35 + v15);
            sum[v33]=hc_load_vector<half,width,BITS>(x+v34,v[v33]);
        }
        auto v31 = 0u;
        #pragma clang loop unroll(full)
        for (; v31 < uint(columns); v31 += 1u) {
            auto v40 = (v13 + v31);
            auto v43 = (v40 >= uint(OUTPUTS));
            if (v43) {
                v40 = (uint(OUTPUTS) - 1u);
            }
            auto v44 = (draft == 1u);
            if (v44) {
                auto v45 = selected[v31];
                v40 = v45;
            }
            auto v47 = v40;
            auto v48 = (uint(INPUTS) / uint(GS));
            auto v46 = (v47 * v48);
            auto v49 = (v15 / uint(GS));
            auto v41 = (v46 + v49);
            auto v51 = v40;
            auto v53 = (uint(INPUTS) * uint(BITS));
            auto v52 = (v53 / 8u);
            auto v50 = (v51 * v52);
            auto v55 = (v15 * uint(BITS));
            auto v54 = (v55 / 8u);
            auto v42 = (v50 + v54);
            v30 = 0u;
            #pragma clang loop unroll(full)
            for (; v30 < uint(TILE); v30 += 1u) {
                auto v57 = v30;
                auto v58 = v31;
                auto v60 = acc[v30][v31];
                auto v61 = hc_qdot<width,BITS>(weights+v42,v[v30],scales[v41],biases[v41],sum[v30]);
                auto v59 = (v60 + v61);
                acc[v57][v58]=v59;
            }
        }
        auto v63 = v15;
        auto v64 = (32u * width);
        v15 = (v63 + v64);
    }
    auto v16 = 0u;
    #pragma clang loop unroll(full)
    for (; v16 < uint(TILE); v16 += 1u) {
        auto v66 = -INFINITY;
        auto v67 = 0u;
        auto v68 = 0u;
        #pragma clang loop unroll(full)
        for (; v68 < uint(columns); v68 += 1u) {
            auto v71 = acc[v16][v68];
            auto v70 = simd_sum(v71);
            auto v72 = (lane == 0u);
            if (v72) {
                auto v73 = (candidates == 1u);
                if (v73) {
                    auto v74 = float(half(v70));
                    auto v75 = (v74 > v66);
                    if (v75) {
                        v66 = v74;
                        auto v76 = v68;
                        v67 = v76;
                    }
                } else {
                    auto v78 = (v13 + v68);
                    auto v77 = (v78 < uint(OUTPUTS));
                    if (v77) {
                        auto v83 = (group.y * uint(TILE));
                        auto v82 = (v83 + v16);
                        auto v81 = (v82 * uint(OUTPUTS));
                        auto v80 = (v81 + v13);
                        auto v79 = (v80 + v68);
                        store_projection(v79, v70);
                    }
                }
            }
        }
        auto v85 = (candidates == 1u);
        if (v85) {
            auto v86 = (lane == 0u);
            if (v86) {
                auto v91 = (group.y * uint(TILE));
                auto v90 = (v91 + v16);
                auto v89 = (v90 * uint(OUTPUTS));
                auto v88 = (v89 + v13);
                auto v87 = (v88 / uint(columns));
                store_projection(2u*(v87),v66),store_projection(2u*(v87)+1u,v67);
            }
        }
    }

#undef store_projection
#undef selection_at
}
)msl";
}
inline constexpr char append_index[] = R"msl(#include <metal_stdlib>
using namespace metal;
kernel void append_index(device const half* old,device const half* rows,device half* dst,
    device const uint& start,constant uint& count,constant uint& stride,constant uint& reuse,constant uint& capacity,
    device const float* scale,device const float* freq,constant uint& transform,
    uint group [[threadgroup_position_in_grid]],uint col [[thread_index_in_threadgroup]]){

threadgroup half pooled[128]; half values[4];
    auto v8 = (start / 4u);
    auto v9 = (start + count);
    auto v10 = group;
    auto v12 = (reuse != 0u);
    if (v12) {
        v10 = (v10 + v8);
    }
    auto v14 = (16u + v10);
    auto v13 = (v14 * 128u);
    auto v11 = (v13 + col);
    auto v15 = (v10 < v8);
    if (v15) {
        auto v16 = float(old[v11]);
        dst[v11]=half(v16);
        return;
    }
    auto v19 = v10;
    auto v20 = (v9 / 4u);
    auto v18 = (v19 < v20);
    if (v18) {
        auto v21 = as_type<float>(0u);
        auto v22 = (v10 * 4u);
        while (true) {
            auto v25 = v22;
            auto v27 = (v10 * 4u);
            auto v26 = (v27 + 4u);
            auto v24 = (v25 < v26);
            if (v24) {
                auto v28 = (v22 < start);
                if (v28) {
                    auto v29 = v21;
                    auto v33 = (v22 % 16u);
                    auto v32 = (v33 * 128u);
                    auto v31 = (v32 + col);
                    auto v30 = float(old[v31]);
                    v21 = (v29 + v30);
                } else {
                    auto v34 = v21;
                    auto v38 = (v22 - start);
                    auto v37 = (v38 * stride);
                    auto v36 = (v37 + col);
                    auto v35 = float(rows[v36]);
                    v21 = (v34 + v35);
                }
                v22 = (v22 + 1u);
            } else {
                break;
            }
        }
        auto v39 = (v21 * as_type<float>(1048576000u));
        auto v23 = float(half(v39));
        auto v40 = (transform != 0u);
        if (v40) {
            pooled[col]=half(v23);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v43 = (col < 32u);
            if (v43) {
                auto v44 = as_type<float>(0u);
                auto v45 = 0u;
                #pragma clang loop unroll(full)
                for (; v45 < 4u; v45 += 1u) {
                    auto v50 = (4u * col);
                    auto v49 = (v50 + v45);
                    auto v48 = float(pooled[v49]);
                    values[v45]=half(v48);
                    auto v52 = v44;
                    auto v53 = (v48 * v48);
                    v44 = (v52 + v53);
                }
                auto v56 = simd_sum(v44);
                auto v55 = (v56 / as_type<float>(1124073472u));
                auto v54 = (v55 + as_type<float>(897988541u));
                auto v46 = precise::rsqrt(v54);
                v45 = 0u;
                #pragma clang loop unroll(full)
                for (; v45 < 4u; v45 += 1u) {
                    auto v59 = (4u * col);
                    auto v58 = (v59 + v45);
                    auto v62 = float(values[v45]);
                    auto v61 = (v62 * v46);
                    auto v63 = float(scale[v58]);
                    auto v60 = (v61 * v63);
                    pooled[v58]=half(v60);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v66 = float(pooled[col]);
            v23 = v66;
            auto v67 = (col < 64u);
            if (v67) {
                auto v68 = (col % 32u);
                auto v75 = (4u * v10);
                auto v74 = float(v75);
                auto v76 = freq[v68];
                auto v69 = (v74 * v76);
                auto v70 = metal::fast::cos(v69);
                auto v71 = metal::fast::sin(v69);
                auto v72 = float(pooled[v68]);
                auto v77 = (v68 + 32u);
                auto v73 = float(pooled[v77]);
                auto v78 = (col < 32u);
                if (v78) {
                    auto v81 = (v73 * v71);
                    auto v80 = (as_type<float>(0u) - v81);
                    auto v79 = metal::fma(v72, v70, v80);
                    v23 = v79;
                } else {
                    auto v83 = (v72 * v71);
                    auto v82 = metal::fma(v73, v70, v83);
                    v23 = v82;
                }
            }
        }
        dst[v11]=half(v23);
    } else {
        auto v85 = (reuse == 0u);
        if (v85) {
            auto v86 = (v10 < capacity);
            if (v86) {
                dst[v11]=half(as_type<float>(0u));
            }
        }
    }
    auto v88 = (v10 == v8);
    if (v88) {
        auto v89 = 0u;
        #pragma clang loop unroll(full)
        for (; v89 < 16u; v89 += 1u) {
            auto v94 = (v9 - 1u);
            auto v97 = (v9 - 1u);
            auto v96 = (v97 - v89);
            auto v95 = (v96 % 16u);
            auto v91 = (v94 - v95);
            auto v98 = (v89 * 128u);
            auto v92 = (v98 + col);
            auto v93 = as_type<float>(0u);
            auto v99 = (v91 < v9);
            if (v99) {
                auto v100 = (v91 < start);
                if (v100) {
                    auto v101 = float(old[v92]);
                    v93 = v101;
                } else {
                    auto v105 = (v91 - start);
                    auto v104 = (v105 * stride);
                    auto v103 = (v104 + col);
                    auto v102 = float(rows[v103]);
                    v93 = v102;
                }
            }
            dst[v92]=half(v93);
        }
    }

}
)msl";
inline std::string attention_rms(unsigned rotate, unsigned row, unsigned pitch){
    return R"msl(#define ROTATE )msl" + std::to_string(rotate) + R"msl(
#define ROW )msl" + std::to_string(row) + R"msl(
#define PITCH )msl" + std::to_string(pitch) + R"msl(

    #include <metal_stdlib>
    using namespace metal;
    kernel void attention_rms(device const half* x,device const float* scale,device half* y,
        #if ROTATE
        device const float* freq,device const uint& offset,
        #endif
        uint lane [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]],
        uint3 groups [[threadgroups_per_grid]],uint3 size [[threads_per_threadgroup]]){
        #if !ROTATE
        constexpr uint offset=0;
        constexpr float freq[32]={};
        #endif

threadgroup float partial[2];
    auto v9 = (size.x * 4u);
    auto v17 = (group.x * v9);
    auto v18 = (lane * 4u);
    auto v10 = (v17 + v18);
    auto v11 = v10;
    auto v19 = (uint(ROW) > 0u);
    if (v19) {
        auto v21 = (group.x * uint(ROW));
        auto v22 = (group.y * uint(PITCH));
        auto v20 = (v21 + v22);
        auto v23 = (lane * 4u);
        v11 = (v20 + v23);
        auto v24 = v10;
        auto v26 = (group.y * groups.x);
        auto v25 = (v26 * v9);
        v10 = (v24 + v25);
    }
    auto v12 = as_type<float>(0u);
    auto v13 = 0u;
    #pragma clang loop unroll(full)
    for (; v13 < 4u; v13 += 1u) {
        auto v29 = (v11 + v13);
        auto v28 = float(x[v29]);
        auto v30 = v12;
        auto v31 = (v28 * v28);
        v12 = (v30 + v31);
    }
    auto v14 = simd_sum(v12);
    auto v33 = (lane % 32u);
    auto v32 = (v33 == 0u);
    if (v32) {
        auto v34 = (lane / 32u);
        partial[v34]=float(v14);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v15 = float(partial[0u]);
    auto v37 = (v9 == 256u);
    if (v37) {
        auto v38 = v15;
        auto v39 = float(partial[1u]);
        v15 = (v38 + v39);
    }
    auto v42 = v15;
    auto v43 = float(v9);
    auto v41 = (v42 / v43);
    auto v40 = (v41 + as_type<float>(897988541u));
    auto v16 = precise::rsqrt(v40);
    v13 = 0u;
    #pragma clang loop unroll(full)
    for (; v13 < 4u; v13 += 1u) {
        auto v47 = (lane * 4u);
        auto v45 = (v47 + v13);
        auto v51 = (v11 + v13);
        auto v50 = float(x[v51]);
        auto v49 = (v50 * v16);
        auto v52 = float(scale[v45]);
        auto v48 = (v49 * v52);
        auto v46 = float(half(v48));
        auto v54 = (uint(ROTATE) * 64u);
        auto v53 = (v45 < v54);
        if (v53) {
            auto v55 = simd_shuffle_xor(v46,ushort(8u));
            auto v56 = (v45 < 32u);
            if (v56) {
                auto v61 = (offset + group.x);
                auto v60 = float(v61);
                auto v62 = freq[v45];
                auto v57 = (v60 * v62);
                auto v58 = metal::fast::cos(v57);
                auto v59 = metal::fast::sin(v57);
                auto v63 = (v10 + v13);
                auto v66 = (as_type<float>(3212836864u) * v55);
                auto v65 = (v66 * v59);
                auto v64 = metal::fma(v46, v58, v65);
                y[v63]=half(v64);
                auto v69 = (v10 + v13);
                auto v68 = (v69 + 32u);
                auto v71 = (v46 * v59);
                auto v70 = metal::fma(v55, v58, v71);
                y[v68]=half(v70);
            }
        } else {
            auto v73 = (v10 + v13);
            y[v73]=half(v46);
        }
    }

    }
)msl";
}
inline constexpr char column_dot[] = R"msl(#include <metal_stdlib>
using namespace metal;
template<typename X,typename W>
inline constexpr uint column_width(){


    auto v3 = 4u;
    auto v4 = (uint(sizeof(X)) == 2u);
    if (v4) {
        auto v5 = (uint(metal::is_same<W,half>::value) == 1u);
        if (v5) {
            v3 = 8u;
        }
    }
    auto v2 = v3;
    return v2;

}
template<typename X,typename W>
inline float column_dot(device const X* x,device const W* w,uint k,uint m,
                        uint lane,uint warp,threadgroup float* partial){
    constexpr uint count=column_width<X,W>();
    float result;

float4 acc;
    auto v5 = as_type<float>(0u);
    auto v6 = (m == 1u);
    if (v6) {
        auto v7 = 0u;
        for (; v7 < k; v7 += 16384u) {
            acc=0.f;
            auto v9 = (lane * count);
            while (v9 < 1024u) {
                auto v16 = v7;
                auto v17 = (warp * 1024u);
                auto v15 = (v16 + v17);
                auto v13 = (v15 + v9);
                auto v14 = 0u;
                for (; v14 < count; v14 += 1u) {
                    auto v19 = (v13 + v14);
                    auto v20 = (v19 < k);
                    if (v20) {
                        auto v21 = (v14 % 4u);
                        auto v23 = float(x[v19]);
                        auto v24 = float(w[v19]);
                        auto v26 = (v14 % 4u);
                        auto v25 = float(acc[v26]);
                        auto v22 = metal::fma(v23, v24, v25);
                        acc[v21]=float(v22);
                    }
                }
                auto v28 = v9;
                auto v29 = (32u * count);
                v9 = (v28 + v29);
            }
            auto v33 = float(acc[0u]);
            auto v34 = float(acc[1u]);
            auto v32 = (v33 + v34);
            auto v35 = float(acc[2u]);
            auto v31 = (v32 + v35);
            auto v36 = float(acc[3u]);
            auto v30 = (v31 + v36);
            auto v10 = simd_sum(v30);
            auto v37 = (lane == 0u);
            if (v37) {
                partial[warp]=float(v10);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v40 = (warp == 0u);
            if (v40) {
                auto v41 = as_type<float>(0u);
                auto v42 = (lane < 16u);
                if (v42) {
                    auto v43 = float(partial[lane]);
                    v41 = v43;
                }
                auto v44 = v5;
                auto v45 = simd_sum(v41);
                v5 = (v44 + v45);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        auto v47 = 32u;
        auto v48 = 1u;
        auto v51 = (m == 0u);
        if (v51) {
            v47 = 8u;
        } else {
            auto v52 = (k <= 64u);
            if (v52) {
                v47 = 4u;
            } else {
                auto v54 = (16u * m);
                auto v53 = (k >= v54);
                if (v53) {
                    v48 = 8u;
                }
            }
        }
        auto v56 = (warp * 32u);
        auto v55 = (v56 + lane);
        auto v49 = (v55 * 4u);
        while (v49 < k) {
            auto v58 = 0u;
            #pragma clang loop unroll(full)
            for (; v58 < 4u; v58 += 1u) {
                auto v61 = (v49 + v58);
                auto v60 = (v61 < k);
                if (v60) {
                    auto v64 = (v49 + v58);
                    auto v63 = float(x[v64]);
                    auto v66 = (v49 + v58);
                    auto v65 = float(w[v66]);
                    auto v62 = metal::fma(v63, v65, v5);
                    v5 = v62;
                }
            }
            auto v67 = v49;
            auto v69 = (v47 * v48);
            auto v68 = (v69 * 4u);
            v49 = (v67 + v68);
        }
        auto v50 = (v47 / 2u);
        for (; v50 > 0u; v50 /= 2u) {
            auto v71 = v5;
            auto v72 = simd_shuffle_down(v5,ushort(v50));
            v5 = (v71 + v72);
        }
        auto v73 = (v48 > 1u);
        if (v73) {
            auto v74 = (lane == 0u);
            if (v74) {
                partial[warp]=float(v5);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v78 = (warp + lane);
            auto v77 = (v78 == 0u);
            if (v77) {
                v49 = 1u;
                for (; v49 < 8u; v49 += 1u) {
                    auto v80 = v5;
                    auto v81 = float(partial[v49]);
                    v5 = (v80 + v81);
                }
            }
        }
    }
    result=v5;

    return result;
}
)msl";
inline std::string combine_routes(const std::string& sigmoid, unsigned sorted){
    return R"msl(#include <metal_stdlib>
)msl" + sigmoid + R"msl(
#define SORTED )msl" + std::to_string(sorted) + R"msl(

    kernel void combine_routes(device const half* values,device const half* scores,
    #if SORTED
        device const uint* inverse,
    #endif
        device const half* shared,device const half* gate,device half* result,
        uint3 thread_position_in_grid [[thread_position_in_grid]]){

float sums[4]={};
#if SORTED
#define route_position(index) inverse[index]
#else
#define route_position(index) (index)
#endif
    auto v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 8u; v2 += 1u) {
        auto v9 = (thread_position_in_grid.y * 8u);
        auto v5 = (v9 + v2);
        auto v11 = route_position(v5);
        auto v10 = (v11 * 2048u);
        auto v12 = (thread_position_in_grid.x * 4u);
        auto v6 = (v10 + v12);
        auto v7 = float(scores[v5]);
        auto v8 = 0u;
        #pragma clang loop unroll(full)
        for (; v8 < 4u; v8 += 1u) {
            auto v17 = (v6 + v8);
            auto v16 = float(values[v17]);
            auto v15 = (v16 * v7);
            auto v14 = float(half(v15));
            auto v18 = v8;
            auto v21 = sums[v8];
            auto v20 = (v21 + v14);
            auto v19 = float(half(v20));
            sums[v18]=v19;
        }
    }
    auto v23 = float(gate[thread_position_in_grid.y]);
    auto v3 = float(gabbro_mlx_sigmoid(half(v23)));
    v2 = 0u;
    #pragma clang loop unroll(full)
    for (; v2 < 4u; v2 += 1u) {
        auto v28 = (thread_position_in_grid.y * 2048u);
        auto v29 = (thread_position_in_grid.x * 4u);
        auto v27 = (v28 + v29);
        auto v25 = (v27 + v2);
        auto v31 = float(shared[v25]);
        auto v30 = (v3 * v31);
        auto v26 = float(half(v30));
        auto v33 = sums[v2];
        auto v32 = (v33 + v26);
        result[v25]=half(v32);
    }

}
)msl";
}
inline std::string dense(const std::string& input, const std::string& weight, const std::string& result, const std::string& column){
    return R"msl(#define Input )msl" + input + R"msl(
#define Weight )msl" + weight + R"msl(
#define Result )msl" + result + R"msl(
)msl" + column + R"msl(
#include <metal_simdgroup_matrix>
kernel void dense_vector(device const Input* x,device const Weight* w,constant uint4& d,
    device Result* out,uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]){

threadgroup float partial[16];
    auto v7 = (pos.y * d.z);
    auto v8 = (pos.x * d.z);
    auto v6 = column_dot(x+v7,w+v8,d.z,d.w,lane,warp,partial);
    auto v10 = (lane + warp);
    auto v9 = (v10 == 0u);
    if (v9) {
        auto v12 = (pos.y * d.y);
        auto v11 = (v12 + pos.x);
        out[v11]=Result(v6);
    }

}
kernel void dense_tile(device const Input* x,device const Weight* w,constant uint4& d,
    device Result* out,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){

float2 total=0;
    simdgroup_float8x8 left,right,acc;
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
    auto v21 = (tile.y * 8u);
    auto v9 = (v21 + v7);
    auto v22 = (tile.x * 8u);
    auto v10 = (v22 + v8);
    auto v24 = (d.z / d.w);
    auto v23 = (v24 / 16u);
    auto v11 = (v23 * 16u);
    auto v12 = 0u;
    for (; v12 < d.w; v12 += 1u) {
        acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        auto v26 = v11;
        auto v31 = (v12 + 1u);
        auto v30 = (v31 == d.w);
        if (v30) {
            auto v32 = (v12 * v11);
            v26 = (d.z - v32);
        }
        auto v27 = 0u;
        auto v33 = (d.w == 1u);
        if (v33) {
            v27 = (v26 % 16u);
        }
        auto v28 = 0u;
        for (; v28 < v26; v28 += 8u) {
            auto v37 = (v12 * v11);
            auto v35 = (v37 + v28);
            auto v38 = (v28 < v27);
            if (v38) {
                auto v39 = (v35 + v26);
                v35 = (v39 - v27);
            } else {
                auto v40 = v35;
                auto v43 = (v27 + 7u);
                auto v42 = (v43 / 8u);
                auto v41 = (v42 * 8u);
                v35 = (v40 - v41);
            }
            auto v36 = 0u;
            #pragma clang loop unroll(full)
            for (; v36 < 2u; v36 += 1u) {
                auto v45 = as_type<float>(0u);
                auto v46 = as_type<float>(0u);
                auto v47 = (v9 < d.x);
                if (v47) {
                    auto v50 = (v35 + v8);
                    auto v49 = (v50 + v36);
                    auto v48 = (v49 < d.z);
                    if (v48) {
                        auto v55 = (v9 * d.z);
                        auto v54 = (v55 + v35);
                        auto v53 = (v54 + v8);
                        auto v52 = (v53 + v36);
                        auto v51 = float(x[v52]);
                        v45 = v51;
                    }
                }
                auto v57 = (v10 + v36);
                auto v56 = (v57 < d.y);
                if (v56) {
                    auto v59 = (v35 + v7);
                    auto v58 = (v59 < d.z);
                    if (v58) {
                        auto v64 = (v10 + v36);
                        auto v63 = (v64 * d.z);
                        auto v62 = (v63 + v35);
                        auto v61 = (v62 + v7);
                        auto v60 = float(w[v61]);
                        v46 = v60;
                    }
                }
                left.thread_elements()[v36]=v45;
                right.thread_elements()[v36]=v46;
            }
            simdgroup_multiply_accumulate(acc,left,right,acc);
        }
        auto v69 = total[0u];
        auto v70 = acc.thread_elements()[0u];
        auto v68 = (v69 + v70);
        total[0u]=v68;
        auto v73 = total[1u];
        auto v74 = acc.thread_elements()[1u];
        auto v72 = (v73 + v74);
        total[1u]=v72;
    }
    auto v76 = (v9 < d.x);
    if (v76) {
        auto v77 = 0u;
        #pragma clang loop unroll(full)
        for (; v77 < 2u; v77 += 1u) {
            auto v80 = (v10 + v77);
            auto v79 = (v80 < d.y);
            if (v79) {
                auto v83 = (v9 * d.y);
                auto v82 = (v83 + v10);
                auto v81 = (v82 + v77);
                auto v84 = total[v77];
                out[v81]=Result(v84);
            }
        }
    }

}
)msl";
}
inline std::string embedding(unsigned streams, unsigned bits, unsigned group, const std::string& value){
    return R"msl(#define STREAMS )msl" + std::to_string(streams) + R"msl(
#define BITS )msl" + std::to_string(bits) + R"msl(
#define GROUP )msl" + std::to_string(group) + R"msl(
#define Value )msl" + value + R"msl(

        #include <metal_stdlib>
        using namespace metal;
        kernel void token_streams(device const int* ids,
        #if BITS
            device const uchar* packed,device const Value* scales,device const Value* biases,
        #else
            device const Value* dense,
        #endif
            device Value* streams,uint2 pos [[thread_position_in_grid]]){
        #if BITS


    auto v13 = uint(ids[pos.y]);
    auto v12 = (v13 * 2048u);
    auto v5 = (v12 + pos.x);
    auto v15 = (v5 / 8u);
    auto v14 = (v15 * uint(BITS));
    auto v18 = (v5 % 8u);
    auto v17 = (v18 * uint(BITS));
    auto v16 = (v17 / 8u);
    auto v6 = (v14 + v16);
    auto v20 = (v5 % 8u);
    auto v19 = (v20 * uint(BITS));
    auto v7 = (v19 % 8u);
    auto v8 = uint(packed[v6]);
    auto v22 = (v7 + uint(BITS));
    auto v21 = (v22 > 8u);
    if (v21) {
        auto v23 = v8;
        auto v26 = (v6 + 1u);
        auto v25 = uint(packed[v26]);
        auto v24 = (v25 << 8u);
        v8 = (v23 | v24);
    }
    auto v27 = (v8 >> v7);
    auto v29 = (1u << uint(BITS));
    auto v28 = (v29 - 1u);
    auto v9 = (v27 & v28);
    auto v30 = (v5 / uint(GROUP));
    auto v10 = float(fma(scales[v30],Value(v9),biases[v30]));
    auto v11 = 0u;
    for (; v11 < uint(STREAMS); v11 += 1u) {
        auto v35 = (pos.y * uint(STREAMS));
        auto v34 = (v35 + v11);
        auto v33 = (v34 * 2048u);
        auto v32 = (v33 + pos.x);
        streams[v32]=Value(v10);
    }

        #else


    auto v6 = uint(ids[pos.y]);
    auto v5 = (v6 * 2048u);
    auto v3 = (v5 + pos.x);
    auto v4 = 0u;
    for (; v4 < uint(STREAMS); v4 += 1u) {
        auto v11 = (pos.y * uint(STREAMS));
        auto v10 = (v11 + v4);
        auto v9 = (v10 * 2048u);
        auto v8 = (v9 + pos.x);
        streams[v8]=dense[v3];
    }

        #endif
        }
)msl";
}
inline constexpr char expert_dot[] = R"msl(// Adapted from oMLX qwen35_moe_routed_decode and the local D30 vec/prevec kernels.
constant constexpr int ROUTED_GROUP=64,SHARED_BITS=8;
constant constexpr int SHARED_GROUP=128,GATE_GROUP=64;
template<typename F>
METAL_FUNC F subtotal(const thread F* x,uint base,uint width){
    F total=x[base];


    auto v2 = 1u;
    for (; v2 < width; v2 += 1u) {
        auto v5 = total;
        auto v7 = (base + v2);
        auto v6 = x[v7];
        auto v4 = (v5 + v6);
        total=v4;
    }

    return total;
}
template<int bits,typename F>
METAL_FUNC F prepare_expert(thread F* x,thread F* a,thread F* coeff){
    F sum=0;


    auto v1 = 0u;
    auto v2 = (uint(bits) == 3u);
    if (v2) {
        for (; v1 < 16u; v1 += 8u) {
            auto v6 = sum;
            auto v7 = subtotal(x,v1,8u);
            auto v5 = (v6 + v7);
            sum=v5;
            auto v4 = 0u;
            #pragma clang loop unroll(full)
            for (; v4 < 8u; v4 += 1u) {
                auto v10 = (v1 + v4);
                auto v13 = (v1 + v4);
                auto v12 = x[v13];
                auto v17 = (3u * v4);
                auto v16 = (v17 % 8u);
                auto v15 = (1u << v16);
                auto v14 = float(v15);
                auto v11 = (v12 / v14);
                a[v10]=v11;
            }
        }
        auto v19 = a[0u];
        coeff[0u]=v19;
        auto v21 = a[1u];
        coeff[1u]=v21;
        auto v23 = a[2u];
        coeff[2u]=v23;
        auto v25 = a[2u];
        coeff[3u]=v25;
        auto v28 = a[3u];
        auto v27 = (v28 / as_type<float>(1132462080u));
        coeff[4u]=v27;
        auto v31 = a[4u];
        auto v30 = (v31 / as_type<float>(1132462080u));
        coeff[5u]=v30;
        auto v34 = a[5u];
        auto v33 = (v34 / as_type<float>(1132462080u));
        coeff[6u]=v33;
        auto v37 = a[5u];
        auto v36 = (v37 * as_type<float>(1132462080u));
        coeff[7u]=v36;
        auto v39 = a[6u];
        coeff[8u]=v39;
        auto v41 = a[7u];
        coeff[9u]=v41;
        auto v44 = a[8u];
        auto v43 = (v44 / as_type<float>(1132462080u));
        coeff[10u]=v43;
        auto v47 = a[9u];
        auto v46 = (v47 / as_type<float>(1132462080u));
        coeff[11u]=v46;
        auto v50 = a[10u];
        auto v49 = (v50 / as_type<float>(1132462080u));
        coeff[12u]=v49;
        auto v53 = a[10u];
        auto v52 = (v53 * as_type<float>(1132462080u));
        coeff[13u]=v52;
        auto v55 = a[11u];
        coeff[14u]=v55;
        auto v57 = a[12u];
        coeff[15u]=v57;
        auto v59 = a[13u];
        coeff[16u]=v59;
        auto v61 = a[13u];
        coeff[17u]=v61;
        auto v64 = a[14u];
        auto v63 = (v64 / as_type<float>(1132462080u));
        coeff[18u]=v63;
        auto v67 = a[15u];
        auto v66 = (v67 / as_type<float>(1132462080u));
        coeff[19u]=v66;
    } else {
        auto v69 = (uint(bits) == 4u);
        if (v69) {
            for (; v1 < 16u; v1 += 4u) {
                auto v73 = sum;
                auto v74 = subtotal(x,v1,4u);
                auto v72 = (v73 + v74);
                sum=v72;
                auto v71 = 0u;
                #pragma clang loop unroll(full)
                for (; v71 < 4u; v71 += 1u) {
                    auto v77 = (v1 + v71);
                    auto v80 = (v1 + v71);
                    auto v79 = x[v80];
                    auto v83 = (4u * v71);
                    auto v82 = (1u << v83);
                    auto v81 = float(v82);
                    auto v78 = (v79 / v81);
                    a[v77]=v78;
                }
            }
        } else {
            for (; v1 < 8u; v1 += 1u) {
                auto v87 = sum;
                auto v88 = subtotal(x,v1,1u);
                auto v86 = (v87 + v88);
                sum=v86;
                auto v90 = v1;
                auto v91 = x[v1];
                a[v90]=v91;
            }
        }
    }

    return sum;
}
template<int bits,int group,int K,typename F,typename T>
METAL_FUNC F expert_product(const device uint8_t* weights,const device T* scales,const device T* biases,
                            size_t row,uint col,const thread F* a,const thread F* coeff,F sum){
    const device uint8_t* p;
    float scale,bias;
    F dot=0;
    ushort4 words;


    auto v9 = (uint(K) * uint(bits));
    auto v8 = (v9 / 8u);
    auto v7 = (uint(row) * v8);
    auto v11 = (col * uint(bits));
    auto v10 = (v11 / 8u);
    auto v6 = (v7 + v10);
    auto v14 = (uint(K) / uint(group));
    auto v13 = (uint(row) * v14);
    auto v15 = (col / uint(group));
    auto v12 = (v13 + v15);
    p=weights+v6; scale=scales[v12]; bias=biases[v12];
    auto v17 = (uint(bits) == 3u);
    if (v17) {
        words=ushort4(ushort3(*((const device packed_ushort3*)p)),0);
        auto v20 = dot;
        auto v24 = uint(words[0u]);
        auto v23 = (v24 & 7u);
        auto v22 = half(ushort(v23));
        auto v25 = coeff[0u];
        auto v21 = (v22 * v25);
        auto v19 = (v20 + v21);
        dot=v19;
        auto v28 = dot;
        auto v32 = uint(words[0u]);
        auto v31 = (v32 & 56u);
        auto v30 = half(ushort(v31));
        auto v33 = coeff[1u];
        auto v29 = (v30 * v33);
        auto v27 = (v28 + v29);
        dot=v27;
        auto v36 = dot;
        auto v40 = uint(words[0u]);
        auto v39 = (v40 & 192u);
        auto v38 = half(ushort(v39));
        auto v41 = coeff[2u];
        auto v37 = (v38 * v41);
        auto v35 = (v36 + v37);
        dot=v35;
        auto v44 = dot;
        auto v48 = uint(words[0u]);
        auto v47 = (v48 & 256u);
        auto v46 = half(ushort(v47));
        auto v49 = coeff[3u];
        auto v45 = (v46 * v49);
        auto v43 = (v44 + v45);
        dot=v43;
        auto v52 = dot;
        auto v56 = uint(words[0u]);
        auto v55 = (v56 & 3584u);
        auto v54 = half(ushort(v55));
        auto v57 = coeff[4u];
        auto v53 = (v54 * v57);
        auto v51 = (v52 + v53);
        dot=v51;
        auto v60 = dot;
        auto v64 = uint(words[0u]);
        auto v63 = (v64 & 28672u);
        auto v62 = half(ushort(v63));
        auto v65 = coeff[5u];
        auto v61 = (v62 * v65);
        auto v59 = (v60 + v61);
        dot=v59;
        auto v68 = dot;
        auto v72 = uint(words[0u]);
        auto v71 = (v72 & 32768u);
        auto v70 = half(ushort(v71));
        auto v73 = coeff[6u];
        auto v69 = (v70 * v73);
        auto v67 = (v68 + v69);
        dot=v67;
        auto v76 = dot;
        auto v80 = uint(words[1u]);
        auto v79 = (v80 & 3u);
        auto v78 = half(ushort(v79));
        auto v81 = coeff[7u];
        auto v77 = (v78 * v81);
        auto v75 = (v76 + v77);
        dot=v75;
        auto v84 = dot;
        auto v88 = uint(words[1u]);
        auto v87 = (v88 & 28u);
        auto v86 = half(ushort(v87));
        auto v89 = coeff[8u];
        auto v85 = (v86 * v89);
        auto v83 = (v84 + v85);
        dot=v83;
        auto v92 = dot;
        auto v96 = uint(words[1u]);
        auto v95 = (v96 & 224u);
        auto v94 = half(ushort(v95));
        auto v97 = coeff[9u];
        auto v93 = (v94 * v97);
        auto v91 = (v92 + v93);
        dot=v91;
        auto v100 = dot;
        auto v104 = uint(words[1u]);
        auto v103 = (v104 & 1792u);
        auto v102 = half(ushort(v103));
        auto v105 = coeff[10u];
        auto v101 = (v102 * v105);
        auto v99 = (v100 + v101);
        dot=v99;
        auto v108 = dot;
        auto v112 = uint(words[1u]);
        auto v111 = (v112 & 14336u);
        auto v110 = half(ushort(v111));
        auto v113 = coeff[11u];
        auto v109 = (v110 * v113);
        auto v107 = (v108 + v109);
        dot=v107;
        auto v116 = dot;
        auto v120 = uint(words[1u]);
        auto v119 = (v120 & 49152u);
        auto v118 = half(ushort(v119));
        auto v121 = coeff[12u];
        auto v117 = (v118 * v121);
        auto v115 = (v116 + v117);
        dot=v115;
        auto v124 = dot;
        auto v128 = uint(words[2u]);
        auto v127 = (v128 & 1u);
        auto v126 = half(ushort(v127));
        auto v129 = coeff[13u];
        auto v125 = (v126 * v129);
        auto v123 = (v124 + v125);
        dot=v123;
        auto v132 = dot;
        auto v136 = uint(words[2u]);
        auto v135 = (v136 & 14u);
        auto v134 = half(ushort(v135));
        auto v137 = coeff[14u];
        auto v133 = (v134 * v137);
        auto v131 = (v132 + v133);
        dot=v131;
        auto v140 = dot;
        auto v144 = uint(words[2u]);
        auto v143 = (v144 & 112u);
        auto v142 = half(ushort(v143));
        auto v145 = coeff[15u];
        auto v141 = (v142 * v145);
        auto v139 = (v140 + v141);
        dot=v139;
        auto v148 = dot;
        auto v152 = uint(words[2u]);
        auto v151 = (v152 & 128u);
        auto v150 = half(ushort(v151));
        auto v153 = coeff[16u];
        auto v149 = (v150 * v153);
        auto v147 = (v148 + v149);
        dot=v147;
        auto v156 = dot;
        auto v160 = uint(words[2u]);
        auto v159 = (v160 & 768u);
        auto v158 = half(ushort(v159));
        auto v161 = coeff[17u];
        auto v157 = (v158 * v161);
        auto v155 = (v156 + v157);
        dot=v155;
        auto v164 = dot;
        auto v168 = uint(words[2u]);
        auto v167 = (v168 & 7168u);
        auto v166 = half(ushort(v167));
        auto v169 = coeff[18u];
        auto v165 = (v166 * v169);
        auto v163 = (v164 + v165);
        dot=v163;
        auto v172 = dot;
        auto v176 = uint(words[2u]);
        auto v175 = (v176 & 57344u);
        auto v174 = half(ushort(v175));
        auto v177 = coeff[19u];
        auto v173 = (v174 * v177);
        auto v171 = (v172 + v173);
        dot=v171;
    } else {
        auto v179 = (uint(bits) == 4u);
        if (v179) {
            words=*(const device ushort4*)p;
            auto v180 = 0u;
            #pragma clang loop unroll(full)
            for (; v180 < 4u; v180 += 1u) {
                auto v183 = uint(words[v180]);
                auto v184 = (4u * v180);
                auto v189 = a[v184];
                auto v191 = (v183 & 15u);
                auto v190 = float(v191);
                auto v185 = (v189 * v190);
                auto v193 = (v184 + 1u);
                auto v192 = a[v193];
                auto v195 = (v183 & 240u);
                auto v194 = float(v195);
                auto v186 = (v192 * v194);
                auto v197 = (v184 + 2u);
                auto v196 = a[v197];
                auto v199 = (v183 & 3840u);
                auto v198 = float(v199);
                auto v187 = (v196 * v198);
                auto v201 = (v184 + 3u);
                auto v200 = a[v201];
                auto v203 = (v183 & 61440u);
                auto v202 = float(v203);
                auto v188 = (v200 * v202);
                auto v205 = dot;
                auto v208 = (v185 + v186);
                auto v207 = (v208 + v187);
                auto v206 = (v207 + v188);
                auto v204 = (v205 + v206);
                dot=v204;
            }
        } else {
            auto v210 = 0u;
            #pragma clang loop unroll(full)
            for (; v210 < 8u; v210 += 1u) {
                auto v213 = dot;
                auto v215 = a[v210];
                auto v217 = uint(p[v210]);
                auto v216 = float(v217);
                auto v214 = (v215 * v216);
                auto v212 = (v213 + v214);
                dot=v212;
            }
        }
    }
    auto v219 = scale;
    auto v220 = dot;
    auto v222 = sum;
    auto v223 = bias;
    auto v221 = (v222 * v223);
    auto v5 = metal::fma(v219, v220, v221);
    return v5;

}
template<int bits>
inline constexpr int expert_width(){


    auto v2 = 16u;
    auto v3 = (uint(bits) == 8u);
    if (v3) {
        v2 = 8u;
    }
    auto v1 = v2;
    return v1;

}
template<int bits,int group,typename T,int K,int NA,int NB,typename F>
METAL_FUNC void project(
    const device uint8_t* wa,const device T* sa,const device T* ba,size_t row_a,
    const device uint8_t* wb,const device T* sb,const device T* bb,size_t row_b,
    const device T* input,uint lane,thread F* result,const device T* other=nullptr) {
    constexpr int width=expert_width<bits>();
    static_assert(K%(32*width)==0 && group%width==0);
    F x[width],a[width],coeff[20],sum;


    auto v7 = (uint(NA) + uint(NB));
    auto v8 = 0u;
    for (; v8 < v7; v8 += 1u) {
        result[v8]=0;
    }
    auto v9 = 0u;
    while (v9 < uint(K)) {
        auto v15 = v9;
        auto v16 = (lane * uint(width));
        auto v13 = (v15 + v16);
        auto v14 = 0u;
        #pragma clang loop unroll(full)
        for (; v14 < uint(width); v14 += 1u) {
            auto v18 = v14;
            auto v19 = (v13 + v14);
            if constexpr(metal::is_same<F,float2>::value) x[v18]=float2(input[v19],other[v19]); else x[v18]=input[v19];
        }
        sum=prepare_expert<bits>(x,a,coeff);
        v8 = 0u;
        for (; v8 < v7; v8 += 1u) {
            auto v23 = (v8 < uint(NA));
            if (v23) {
                auto v24 = v8;
                auto v26 = result[v8];
                auto v28 = (uint(row_a) + v8);
                auto v27 = expert_product<bits,group,K>(wa,sa,ba,v28,v13,a,coeff,sum);
                auto v25 = (v26 + v27);
                result[v24]=v25;
            } else {
                auto v30 = v8;
                auto v32 = result[v8];
                auto v35 = (v8 - uint(NA));
                auto v34 = (uint(row_b) + v35);
                auto v33 = expert_product<bits,group,K>(wb,sb,bb,v34,v13,a,coeff,sum);
                auto v31 = (v32 + v33);
                result[v30]=v31;
            }
        }
        auto v37 = v9;
        auto v38 = (32u * uint(width));
        v9 = (v37 + v38);
    }
    v8 = 0u;
    for (; v8 < v7; v8 += 1u) {
        result[v8]=simd_sum(result[v8]);
    }

}
)msl";
inline std::string expert_rows(const std::string& dot, unsigned k, unsigned n, unsigned bits, unsigned rank){
    return R"msl(#include <metal_stdlib>
using namespace metal;
)msl" + dot + R"msl(
constant constexpr int K=)msl" + std::to_string(k) + R"msl(,N=)msl" + std::to_string(n) + R"msl(,BITS=)msl" + std::to_string(bits) + R"msl(,RANK=)msl" + std::to_string(rank) + R"msl(;
        kernel void expert_rows(device const half* x,device const uint* ids,device const uchar* w,
            device const half* scales,device const half* biases,device const uint* tokens,device half* y,
            uint3 tile [[threadgroup_position_in_grid]],uint warp [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]){

float acc[4];
    auto v9 = (tile.x * 8u);
    auto v10 = (warp * 4u);
    auto v7 = (v9 + v10);
    auto v8 = tile.y;
    auto v11 = (uint(K) == 2048u);
    if (v11) {
        auto v12 = (uint(RANK) == 1u);
        if (v12) {
            auto v13 = tokens[tile.y];
            v8 = v13;
        } else {
            v8 = (tile.y / 8u);
        }
    }
    auto v16 = ids[tile.y];
    auto v15 = (v16 * uint(N));
    auto v14 = (v15 + v7);
    auto v17 = (v8 * uint(K));
    project<BITS,ROUTED_GROUP,half,K,4,0,float>(w,scales,biases,v14,w,scales,biases,0,x+v17,lane,acc);
    auto v19 = (lane == 0u);
    if (v19) {
        auto v20 = 0u;
        #pragma clang loop unroll(full)
        for (; v20 < 4u; v20 += 1u) {
            auto v24 = (tile.y * uint(N));
            auto v23 = (v24 + v7);
            auto v22 = (v23 + v20);
            auto v25 = acc[v20];
            y[v22] = half(v25);
        }
    }

        }
)msl";
}
inline std::string expert_swiglu(const std::string& sigmoid){
    return R"msl(#include <metal_stdlib>
)msl" + sigmoid + R"msl(
inline half4 activate(half4 g,half4 u){
        half4 result;


    auto v0 = 0u;
    #pragma clang loop unroll(full)
    for (; v0 < 4u; v0 += 1u) {
        auto v2 = float(g[v0]);
        auto v5 = float(gabbro_mlx_sigmoid(half(v2)));
        auto v4 = (v2 * v5);
        auto v3 = float(half(v4));
        auto v6 = v0;
        auto v8 = float(u[v0]);
        auto v7 = (v3 * v8);
        result[v6]=half(v7);
    }

        return result;
    }
    kernel void packed_swiglu(device const half4* pair,device half4* result,
                              uint i [[thread_position_in_grid]]){


    auto v3 = (i / 128u);
    auto v2 = (v3 * 128u);
    auto v1 = (i + v2);
    auto v4 = (v1 + 128u);
    result[i]=activate(pair[v1],pair[v4]);

    }
    kernel void shared_swiglu(device const half4* g,device const half4* u,device half4* result,
                              uint i [[thread_position_in_grid]]){
        result[i]=activate(g[i],u[i]);
    }
)msl";
}
inline std::string experts(const std::string& header, unsigned inject, unsigned bits, unsigned rows, const std::string& select){
    return R"msl(#include <metal_stdlib>
)msl" + header + R"msl(
#define INJECT )msl" + std::to_string(inject) + R"msl(
#define BITS )msl" + std::to_string(bits) + R"msl(
constant constexpr int M=)msl" + std::to_string(rows) + R"msl(;
            using T=half;
            )msl" + select + R"msl(

            kernel void expert_gate(device const half* x,device const uint* w,
                device const half* scales,device const half* biases,device const uint* rhs,
                device const uint* sg_w,device const half* sg_s,device const half* sg_b,
                device const uint* su_w,device const half* su_s,device const half* su_b,
                device const uint* g_w,device const half* g_s,device const half* g_b,device half* y,
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
                constexpr int K=2048,RPS=2;

float gate[M]={},up[M]={},g[8],u[8];
float result[2 * RPS];
float2 pair[2];
    auto v4 = threadgroup_position_in_grid.y;
    auto v14 = (uint(M) > 1u);
    if (v14) {
        auto v15 = (threadgroup_position_in_grid.y >= uint(M));
        if (v15) {
            auto v17 = (uint(M) + 256u);
            auto v16 = (threadgroup_position_in_grid.y < v17);
            if (v16) {
                auto v22 = (threadgroup_position_in_grid.y - uint(M));
                auto v21 = (v22 * 2u);
                auto v18 = (v21 + simdgroup_index_in_threadgroup);
                auto v19 = (thread_index_in_simdgroup * 8u);
                for (; v19 < 2048u; v19 += 256u) {
                    auto v27 = (v18 * 16u);
                    auto v28 = (v19 / 128u);
                    auto v24 = (v27 + v28);
                    auto v25 = 0u;
                    #pragma clang loop unroll(full)
                    for (; v25 < 8u; v25 += 1u) {
                        auto v30 = v25;
                        auto v33 = (v18 * 2048u);
                        auto v32 = (v33 + v19);
                        auto v31 = (v32 + v25);
                        g[v30]=((device const uchar*)sg_w)[v31],u[v30]=((device const uchar*)su_w)[v31];
                    }
                    auto v26 = 0u;
                    #pragma clang loop unroll(full)
                    for (; v26 < uint(M); v26 += 1u) {
                        auto v36 = as_type<float>(0u);
                        auto v37 = as_type<float>(0u);
                        auto v38 = as_type<float>(0u);
                        v25 = 0u;
                        #pragma clang loop unroll(full)
                        for (; v25 < 8u; v25 += 1u) {
                            auto v43 = (v26 * 2048u);
                            auto v42 = (v43 + v19);
                            auto v41 = (v42 + v25);
                            auto v40 = float(x[v41]);
                            v36 = (v36 + v40);
                            auto v45 = g[v25];
                            auto v44 = metal::fma(v40, v45, v37);
                            v37 = v44;
                            auto v47 = u[v25];
                            auto v46 = metal::fma(v40, v47, v38);
                            v38 = v46;
                        }
                        auto v48 = v26;
                        auto v50 = gate[v26];
                        auto v52 = float(sg_s[v24]);
                        auto v53 = v37;
                        auto v55 = v36;
                        auto v56 = float(sg_b[v24]);
                        auto v54 = (v55 * v56);
                        auto v51 = metal::fma(v52, v53, v54);
                        auto v49 = (v50 + v51);
                        gate[v48]=v49;
                        auto v58 = v26;
                        auto v60 = up[v26];
                        auto v62 = float(su_s[v24]);
                        auto v63 = v38;
                        auto v65 = v36;
                        auto v66 = float(su_b[v24]);
                        auto v64 = (v65 * v66);
                        auto v61 = metal::fma(v62, v63, v64);
                        auto v59 = (v60 + v61);
                        up[v58]=v59;
                    }
                }
                auto v20 = 0u;
                #pragma clang loop unroll(full)
                for (; v20 < uint(M); v20 += 1u) {
                    auto v70 = gate[v20];
                    auto v69 = simd_sum(v70);
                    result[0u]=v69;
                    auto v73 = up[v20];
                    auto v72 = simd_sum(v73);
                    result[1u]=v72;
                    auto v77 = (v20 * 4609u);
                    auto v76 = (v77 + 4096u);
                    auto v75 = (v76 + v18);
                    swiglu_store<T,1>(result,y+v75,thread_index_in_simdgroup);
                }
                return;
            }
            v4 = (threadgroup_position_in_grid.y - 256u);
        }
    }
    auto v5 = (v4 % uint(M));
    auto v6 = (v5 * 2048u);
    auto v7 = (v5 * 4609u);
    auto v8 = (v4 / uint(M));
    auto v79 = (v8 == 0u);
    if (v79) {
        auto v80 = (simdgroup_index_in_threadgroup == 0u);
        if (v80) {
            project<SHARED_BITS,GATE_GROUP,T,K,1,0>((device const uchar*)g_w,g_s,g_b,0,(device const uchar*)g_w,g_s,g_b,0,x+v6,thread_index_in_simdgroup,result);
            auto v82 = (thread_index_in_simdgroup == 0u);
            if (v82) {
                auto v83 = (v7 + 4608u);
                auto v84 = result[0u];
                y[v83] = half(v84);
            }
        }
        return;
    }
    auto v86 = (uint(M) > 1u);
    if (v86) {
        v8 = (v8 + 128u);
    }
    auto v87 = (v8 <= 128u);
    if (v87) {
        auto v90 = (v8 - 1u);
        auto v89 = (v90 * 4u);
        auto v91 = (simdgroup_index_in_threadgroup * 2u);
        auto v88 = (v89 + v91);
        project<SHARED_BITS,SHARED_GROUP,T,K,RPS,RPS>((device const uchar*)sg_w,sg_s,sg_b,v88,(device const uchar*)su_w,su_s,su_b,v88,x+v6,thread_index_in_simdgroup,result);
        auto v94 = (v7 + 4096u);
        auto v93 = (v94 + v88);
        swiglu_store<T,RPS>(result,y+v93,thread_index_in_simdgroup);
        return;
    }
    v8 = (v8 - 129u);
    auto v9 = (v8 / 128u);
    auto v97 = (v8 % 128u);
    auto v96 = (v97 * 4u);
    auto v98 = (simdgroup_index_in_threadgroup * 2u);
    auto v10 = (v96 + v98);
    auto v99 = (v5 * 8u);
    auto v11 = (v99 + v9);
    auto v12 = rhs[v11];
    auto v100 = (uint(M) > 1u);
    if (v100) {
        auto v108 = (v11 / 32u);
        auto v101 = (v108 * 32u);
        auto v102 = (v11 % 32u);
        auto v103 = 0u;
        auto v110 = (v101 + thread_index_in_simdgroup);
        auto v111 = (uint(M) * 8u);
        auto v109 = (v110 < v111);
        if (v109) {
            auto v114 = (v101 + thread_index_in_simdgroup);
            auto v113 = rhs[v114];
            auto v112 = (v113 == v12);
            if (v112) {
                v103 = (1u << thread_index_in_simdgroup);
            }
        }
        auto v104 = simd_sum(v103);
        auto v116 = (1u << v102);
        auto v115 = (v116 - 1u);
        auto v105 = (v104 & v115);
        auto v117 = popcount(v105);
        auto v106 = (v117 & 1u);
        auto v118 = (v104 - v105);
        auto v119 = (1u << v102);
        auto v107 = (v118 - v119);
        auto v121 = (v106 | v107);
        auto v120 = (v121 > 0u);
        if (v120) {
            auto v122 = 0u;
            auto v125 = (v106 > 0u);
            if (v125) {
                auto v126 = clz(v105);
                v122 = (31u - v126);
            } else {
                auto v127 = ctz(v107);
                v122 = v127;
            }
            v122 = (v122 + v101);
            auto v123 = (v10 + v106);
            auto v128 = (v12 * 1024u);
            auto v124 = (v128 + v123);
            auto v129 = (v124 + 512u);
            auto v131 = (v122 / 8u);
            auto v130 = (v131 * 2048u);
            project<BITS,ROUTED_GROUP,T,K,1,1>((device const uchar*)w,scales,biases,v124,(device const uchar*)w,scales,biases,v129,x+v6,thread_index_in_simdgroup,pair,x+v130);
            result[0]=pair[0][0u],result[1]=pair[1][0u];
            auto v136 = (v9 * 512u);
            auto v135 = (v7 + v136);
            auto v134 = (v135 + v123);
            swiglu_store<T,1>(result,y+v134,thread_index_in_simdgroup);
            result[0]=pair[0][1u],result[1]=pair[1][1u];
            auto v142 = (v122 / 8u);
            auto v141 = (v142 * 4609u);
            auto v144 = (v122 % 8u);
            auto v143 = (v144 * 512u);
            auto v140 = (v141 + v143);
            auto v139 = (v140 + v123);
            swiglu_store<T,1>(result,y+v139,thread_index_in_simdgroup);
            return;
        }
    }
    auto v146 = (v12 * 1024u);
    auto v13 = (v146 + v10);
    auto v147 = (v13 + 512u);
    project<BITS,ROUTED_GROUP,T,K,RPS,RPS>((device const uchar*)w,scales,biases,v13,(device const uchar*)w,scales,biases,v147,x+v6,thread_index_in_simdgroup,result);
    auto v151 = (v9 * 512u);
    auto v150 = (v7 + v151);
    auto v149 = (v150 + v10);
    swiglu_store<T,RPS>(result,y+v149,thread_index_in_simdgroup);

            }
            template<int rows>
            inline constexpr int expert_rows_per_step(){


    auto v2 = 4u;
    auto v3 = (uint(rows) == 1u);
    if (v3) {
        v2 = 2u;
    }
    auto v1 = v2;
    return v1;

            }
            kernel void expert_down(device const half* x,device const uint* w,
                device const half* scales,device const half* biases,device const uint* sd_w,
                device const half* sd_s,device const half* sd_b,device const uint* rhs,
                device const half* scores,device half* y,
                #if INJECT
                device const half* hidden,device const half* injection,
                #endif
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
                constexpr int K=512,KS=K,NPART=9,RPS=expert_rows_per_step<M>();
                #if !INJECT
                auto hidden=x;
                auto injection=x;
                #endif

threadgroup T part[NPART * RPS];
float result[RPS];
    auto v6 = (threadgroup_position_in_grid.y % uint(M));
    auto v9 = (threadgroup_position_in_grid.y / uint(M));
    auto v7 = (v9 * uint(RPS));
    auto v8 = (v6 * 4609u);
    auto v10 = (simdgroup_index_in_threadgroup == 8u);
    if (v10) {
        auto v11 = (v8 + 4096u);
        project<SHARED_BITS,SHARED_GROUP,T,KS,RPS,0>((device const uchar*)sd_w,sd_s,sd_b,v7,(device const uchar*)sd_w,sd_s,sd_b,v7,x+v11,thread_index_in_simdgroup,result);
    } else {
        auto v15 = (v6 * 8u);
        auto v14 = (v15 + simdgroup_index_in_threadgroup);
        auto v13 = rhs[v14];
        auto v17 = (v13 * 2048u);
        auto v16 = (v17 + v7);
        auto v19 = (simdgroup_index_in_threadgroup * 512u);
        auto v18 = (v8 + v19);
        project<BITS,ROUTED_GROUP,T,K,RPS,0>((device const uchar*)w,scales,biases,v16,(device const uchar*)w,scales,biases,v16,x+v18,thread_index_in_simdgroup,result);
    }
    auto v21 = (thread_index_in_simdgroup == 0u);
    if (v21) {
        auto v22 = 0u;
        #pragma clang loop unroll(full)
        for (; v22 < uint(RPS); v22 += 1u) {
            auto v25 = (simdgroup_index_in_threadgroup * uint(RPS));
            auto v24 = (v25 + v22);
            auto v26 = result[v22];
            part[v24]=half(v26);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v29 = (simdgroup_index_in_threadgroup == 0u);
    if (v29) {
        auto v30 = (thread_index_in_simdgroup < uint(RPS));
        if (v30) {
            auto v31 = as_type<float>(0u);
            auto v32 = 0u;
            #pragma clang loop unroll(full)
            for (; v32 < 8u; v32 += 1u) {
                auto v41 = (v32 * uint(RPS));
                auto v40 = (v41 + thread_index_in_simdgroup);
                auto v39 = float(part[v40]);
                auto v44 = (v6 * 8u);
                auto v43 = (v44 + v32);
                auto v42 = float(scores[v43]);
                auto v38 = (v39 * v42);
                auto v37 = float(half(v38));
                auto v46 = (v37 + v31);
                auto v45 = float(half(v46));
                v31 = v45;
            }
            auto v48 = (v8 + 4608u);
            auto v47 = float(x[v48]);
            auto v33 = float(gabbro_mlx_sigmoid(half(v47)));
            auto v52 = (8u * uint(RPS));
            auto v51 = (v52 + thread_index_in_simdgroup);
            auto v50 = float(part[v51]);
            auto v49 = (v33 * v50);
            auto v34 = float(half(v49));
            auto v53 = (v31 + v34);
            auto v35 = float(half(v53));
            auto v54 = (uint(INJECT) == 0u);
            if (v54) {
                auto v57 = (v6 * 2048u);
                auto v56 = (v57 + v7);
                auto v55 = (v56 + thread_index_in_simdgroup);
                y[v55] = half(v35);
            } else {
                auto v59 = 0u;
                #pragma clang loop unroll(full)
                for (; v59 < 4u; v59 += 1u) {
                    auto v64 = (v6 * 4u);
                    auto v61 = (v64 + v59);
                    auto v66 = (v61 * 2048u);
                    auto v65 = (v66 + v7);
                    auto v62 = (v65 + thread_index_in_simdgroup);
                    auto v68 = float(injection[v61]);
                    auto v67 = (v35 * v68);
                    auto v63 = float(half(v67));
                    auto v70 = float(hidden[v62]);
                    auto v69 = (v70 + v63);
                    y[v62] = half(v69);
                }
            }
        }
    }

}
)msl";
}
inline std::string gdn_inputs8(const std::string& projection, unsigned tile, unsigned columns){
    return R"msl(#include <metal_stdlib>
)msl" + projection + R"msl(
constant constexpr int TILE=)msl" + std::to_string(tile) + R"msl(,columns=)msl" + std::to_string(columns) + R"msl(;
constant constexpr int INPUTS=2048,OUTPUTS=12352,GS=64,BITS=8,width=8;
inline void store_gdn(device half* qkv,device half* z,device half* a,device half* b,uint index,float value){


    auto v1 = value;
    auto v2 = (index / 12352u);
    auto v3 = (index % 12352u);
    auto v4 = (v3 < 8192u);
    if (v4) {
        auto v6 = (v2 * 8192u);
        auto v5 = (v6 + v3);
        qkv[v5]=half(v1);
    } else {
        auto v8 = (v3 < 12288u);
        if (v8) {
            auto v10 = (v2 * 4096u);
            auto v11 = (v3 - 8192u);
            auto v9 = (v10 + v11);
            z[v9]=half(v1);
        } else {
            auto v13 = (v3 < 12320u);
            if (v13) {
                auto v15 = (v2 * 32u);
                auto v16 = (v3 - 12288u);
                auto v14 = (v15 + v16);
                a[v14]=half(v1);
            } else {
                auto v19 = (v2 * 32u);
                auto v20 = (v3 - 12320u);
                auto v18 = (v19 + v20);
                b[v18]=half(v1);
            }
        }
    }

}
kernel void gdn_inputs8(device const half* x,
    device const uchar* weights,device const half* scales,device const half* biases,
    device half* qkv,device half* z,device half* a,device half* b,
    uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){
    constexpr uint candidates=0;
#define store_projection(i,v) store_gdn(qkv,z,a,b,i,v)

uint selected[columns];
float acc[TILE][columns]={}, v[TILE][width], sum[TILE];
#ifdef DRAFT_ROWS
constexpr uint draft=1;
#define selection_at(i) uint(selection[i])
#else
constexpr uint draft=0;
#define selection_at(i) 0u
#endif
    auto v18 = (group.x * 2u);
    auto v17 = (v18 + simd);
    auto v13 = (v17 * uint(columns));
    auto v19 = (v13 >= uint(OUTPUTS));
    if (v19) {
        return;
    }
    auto v14 = 0u;
    auto v20 = (draft == 1u);
    if (v20) {
        auto v21 = selection_at(0u);
        for (; v14 < uint(columns); v14 += 1u) {
            auto v23 = (v13 + v14);
            auto v24 = (v23 >= v21);
            if (v24) {
                auto v27 = (2u + v23);
                auto v26 = (v27 - v21);
                auto v25 = selection_at(v26);
                v23 = v25;
            }
            selected[v14]=v23;
        }
    }
    auto v15 = (lane * width);
    while (v15 < uint(INPUTS)) {
        auto v30 = 0u;
        #pragma clang loop unroll(full)
        for (; v30 < uint(TILE); v30 += 1u) {
            auto v33 = v30;
            auto v37 = (group.y * uint(TILE));
            auto v36 = (v37 + v30);
            auto v35 = (v36 * uint(INPUTS));
            auto v34 = (v35 + v15);
            sum[v33]=hc_load_vector<half,width,BITS>(x+v34,v[v33]);
        }
        auto v31 = 0u;
        #pragma clang loop unroll(full)
        for (; v31 < uint(columns); v31 += 1u) {
            auto v40 = (v13 + v31);
            auto v43 = (v40 >= uint(OUTPUTS));
            if (v43) {
                v40 = (uint(OUTPUTS) - 1u);
            }
            auto v44 = (draft == 1u);
            if (v44) {
                auto v45 = selected[v31];
                v40 = v45;
            }
            auto v47 = v40;
            auto v48 = (uint(INPUTS) / uint(GS));
            auto v46 = (v47 * v48);
            auto v49 = (v15 / uint(GS));
            auto v41 = (v46 + v49);
            auto v51 = v40;
            auto v53 = (uint(INPUTS) * uint(BITS));
            auto v52 = (v53 / 8u);
            auto v50 = (v51 * v52);
            auto v55 = (v15 * uint(BITS));
            auto v54 = (v55 / 8u);
            auto v42 = (v50 + v54);
            v30 = 0u;
            #pragma clang loop unroll(full)
            for (; v30 < uint(TILE); v30 += 1u) {
                auto v57 = v30;
                auto v58 = v31;
                auto v60 = acc[v30][v31];
                auto v61 = hc_qdot<width,BITS>(weights+v42,v[v30],scales[v41],biases[v41],sum[v30]);
                auto v59 = (v60 + v61);
                acc[v57][v58]=v59;
            }
        }
        auto v63 = v15;
        auto v64 = (32u * width);
        v15 = (v63 + v64);
    }
    auto v16 = 0u;
    #pragma clang loop unroll(full)
    for (; v16 < uint(TILE); v16 += 1u) {
        auto v66 = -INFINITY;
        auto v67 = 0u;
        auto v68 = 0u;
        #pragma clang loop unroll(full)
        for (; v68 < uint(columns); v68 += 1u) {
            auto v71 = acc[v16][v68];
            auto v70 = simd_sum(v71);
            auto v72 = (lane == 0u);
            if (v72) {
                auto v73 = (candidates == 1u);
                if (v73) {
                    auto v74 = float(half(v70));
                    auto v75 = (v74 > v66);
                    if (v75) {
                        v66 = v74;
                        auto v76 = v68;
                        v67 = v76;
                    }
                } else {
                    auto v78 = (v13 + v68);
                    auto v77 = (v78 < uint(OUTPUTS));
                    if (v77) {
                        auto v83 = (group.y * uint(TILE));
                        auto v82 = (v83 + v16);
                        auto v81 = (v82 * uint(OUTPUTS));
                        auto v80 = (v81 + v13);
                        auto v79 = (v80 + v68);
                        store_projection(v79, v70);
                    }
                }
            }
        }
        auto v85 = (candidates == 1u);
        if (v85) {
            auto v86 = (lane == 0u);
            if (v86) {
                auto v91 = (group.y * uint(TILE));
                auto v90 = (v91 + v16);
                auto v89 = (v90 * uint(OUTPUTS));
                auto v88 = (v89 + v13);
                auto v87 = (v88 / uint(columns));
                store_projection(2u*(v87),v66),store_projection(2u*(v87)+1u,v67);
            }
        }
    }

#undef selection_at
#undef store_projection
}
)msl";
}
inline std::string gdn_window(unsigned rows){
    return R"msl(#include <metal_stdlib>
using namespace metal;
constant constexpr int n=)msl" + std::to_string(rows) + R"msl(;
        #define GDN_WINDOW n
        #if )msl" + std::to_string(rows) + R"msl( > 1
#define GDN_FACTORS
#endif
)msl";
}
inline constexpr char gqa[] = R"msl(#include <metal_stdlib>
using namespace metal;
struct Layout {
    uint length,rows,parts,masked,kh,ks,vh,vs;
};
struct Accumulator {
    float peak=-FLT_MAX;
    float mass=0;
    float values[8]={};
    void visit(thread const float* q,device const half* k,device const half* v,
               constant Layout& d,uint t,uint lane){


    auto v4 = as_type<float>(0u);
    auto v5 = 0u;
    #pragma clang loop unroll(full)
    for (; v5 < 8u; v5 += 1u) {
        auto v12 = q[v5];
        auto v14 = (t * d.ks);
        auto v16 = (lane * 8u);
        auto v15 = (v16 + v5);
        auto v13 = float(kv_read(k+v14,v15));
        auto v11 = metal::fma(v12, v13, v4);
        v4 = v11;
    }
    auto v6 = simd_sum(v4);
    auto v17 = peak;
    auto v7 = max(v17,v6);
    auto v19 = peak;
    auto v18 = (v19 - v7);
    auto v8 = metal::fast::exp(v18);
    auto v20 = (v6 - v7);
    auto v9 = metal::fast::exp(v20);
    auto v22 = mass;
    auto v21 = metal::fma(v22, v8, v9);
    peak=v7; mass=v21;
    v5 = 0u;
    #pragma clang loop unroll(full)
    for (; v5 < 8u; v5 += 1u) {
        auto v26 = (t * d.vs);
        auto v28 = (lane * 8u);
        auto v27 = (v28 + v5);
        auto v25 = float(kv_read(v+v26,v27));
        auto v29 = v5;
        auto v31 = values[v5];
        auto v32 = (v9 * v25);
        auto v30 = metal::fma(v31, v8, v32);
        values[v29]=v30;
    }

    }
    void scan(device const half* query,device const half* k,device const half* v,
              device const bool* mask,constant Layout& d,uint row,uint lane,uint part,uint stride,uint start,uint task){

float q[8];
    auto v11 = (row % d.rows);
    auto v16 = (start + v11);
    auto v12 = (v16 + 1u);
    auto v13 = 0u;
    #pragma clang loop unroll(full)
    for (; v13 < 8u; v13 += 1u) {
        auto v18 = v13;
        auto v23 = (row * 256u);
        auto v24 = (lane * 8u);
        auto v22 = (v23 + v24);
        auto v21 = (v22 + v13);
        auto v20 = float(query[v21]);
        auto v19 = (v20 * as_type<float>(1031798784u));
        q[v18]=v19;
    }
    auto v26 = (row / d.rows);
    auto v14 = (v26 / 8u);
    auto v27 = (v14 * d.kh);
    auto v28 = (v14 * d.vh);
    k+=v27; v+=v28;
    auto v30 = (d.masked == 2u);
    if (v30) {
        auto v35 = (stride / 4u);
        auto v34 = (v35 + 257u);
        auto v33 = (v11 * v34);
        auto v36 = (stride / 4u);
        auto v31 = (v33 + v36);
        auto v37 = (task / 256u);
        auto v32 = (v37 & 1023u);
        v13 = 0u;
        while (true) {
            auto v39 = v13;
            auto v40 = (task / 262144u);
            auto v38 = (v39 < v40);
            if (v38) {
                auto v44 = (v32 + v13);
                auto v43 = uint(reinterpret_cast<device const ushort*>(reinterpret_cast<device const uint*>(mask)+v31)[v44]);
                auto v42 = (v43 * 4u);
                auto v45 = (part % 4u);
                auto v41 = (v42 + v45);
                auto v46 = (v41 < v12);
                if (v46) {
                    visit(q,k,v,d,v41,lane);
                }
                v13 = (v13 + 1u);
            } else {
                break;
            }
        }
        return;
    }
    auto v15 = part;
    while (v15 < v12) {
        auto v49 = (d.masked == 0u);
        if (v49) {
            visit(q,k,v,d,v15,lane);
        } else {
            auto v53 = (v11 * d.length);
            auto v52 = (v53 + v15);
            auto v51 = mask[v52];
            if (v51) {
                visit(q,k,v,d,v15,lane);
            }
        }
        v15 = (v15 + stride);
    }

    }
};
kernel void gqa_blocks(device const half* q,device const half* k,device const half* v,
    device const bool* mask,constant Layout& d,device half* partial,device float2* stats,device const uint& start [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],uint3 tid [[thread_position_in_threadgroup]]){

Accumulator acc;
    auto v9 = (group.y + tid.z);
    auto v17 = (group.x * 8u);
    auto v16 = (v17 + tid.y);
    auto v15 = (v16 * d.rows);
    auto v10 = (v15 + v9);
    auto v11 = group.z;
    auto v12 = 0u;
    auto v18 = (d.masked == 2u);
    if (v18) {
        auto v23 = (d.parts / 4u);
        auto v22 = (v23 + 257u);
        auto v21 = (v9 * v22);
        auto v20 = (v21 + group.z);
        auto v19 = reinterpret_cast<device const uint*>(mask)[v20];
        v12 = v19;
        auto v26 = (group.x * 2u);
        auto v27 = (tid.y / 4u);
        auto v25 = (v26 + v27);
        auto v24 = (v25 * d.rows);
        v10 = (v24 + v9);
        auto v29 = (v12 & 255u);
        auto v28 = (v29 * 4u);
        auto v30 = (tid.y % 4u);
        v11 = (v28 + v30);
        auto v32 = (v12 / 262144u);
        auto v31 = (v32 == 0u);
        if (v31) {
            auto v33 = (tid.x == 0u);
            if (v33) {
                auto v35 = (v10 * d.parts);
                auto v34 = (v35 + v11);
                stats[v34]=float2(-FLT_MAX,0.f);
            }
            return;
        }
    }
    acc.scan(q,k,v,mask,d,v10,tid.x,v11,d.parts,start,v12);
    auto v38 = (v10 * d.parts);
    auto v13 = (v38 + v11);
    auto v39 = (tid.x == 0u);
    if (v39) {
        stats[v13]=float2(acc.peak,acc.mass);
    }
    auto v14 = 0u;
    #pragma clang loop unroll(full)
    for (; v14 < 8u; v14 += 1u) {
        auto v44 = (v13 * 256u);
        auto v45 = (tid.x * 8u);
        auto v43 = (v44 + v45);
        auto v42 = (v43 + v14);
        partial[v42]=half(acc.values[v14]);
    }

}
kernel void gqa_finish(device const half* q,device const half* k,device const half* v,
    device const bool* mask,constant Layout& d,device const half* partial,device const float2* stats,
    device half* out,device const uint& start [[buffer(8)]],uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){

threadgroup float2 local[32]; threadgroup float cross[1024]; Accumulator acc;
    auto v11 = (group.x * d.rows);
    auto v7 = (v11 + group.y);
    auto v8 = as_type<float>(1065353216u);
    auto v9 = as_type<float>(0u);
    auto v12 = (d.parts == 0u);
    if (v12) {
        acc.scan(q,k,v,mask,d,v7,lane,simd,32,start,0);
        auto v15 = (lane == 0u);
        if (v15) {
            local[simd]=float2(acc.peak,acc.mass);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v13 = local[lane].x;
        auto v20 = simd_max(v13);
        auto v19 = (v13 - v20);
        auto v18 = metal::fast::exp(v19);
        v8 = v18;
        auto v23 = local[lane].y;
        auto v22 = (v23 * v8);
        auto v21 = simd_sum(v22);
        v9 = v21;
    } else {
        auto v24 = (v7 * d.parts);
        auto v25 = -FLT_MAX;
        auto v26 = lane;
        for (; v26 < d.parts; v26 += 32u) {
            auto v29 = v25;
            auto v31 = (v24 + v26);
            auto v30 = stats[v31].x;
            auto v28 = max(v29,v30);
            v25 = v28;
        }
        auto v32 = simd_max(v25);
        v25 = v32;
        v26 = 0u;
        for (; v26 < d.parts; v26 += 32u) {
            auto v37 = (v24 + v26);
            auto v34 = (v37 + lane);
            auto v39 = stats[v34].y;
            auto v42 = stats[v34].x;
            auto v41 = (v42 - v25);
            auto v40 = metal::fast::exp(v41);
            auto v38 = metal::fma(v39, v40, v9);
            v9 = v38;
            auto v43 = (v24 + v26);
            auto v35 = (v43 + simd);
            auto v36 = 1u;
            auto v44 = (d.masked == 2u);
            if (v44) {
                auto v46 = stats[v35].y;
                auto v45 = (v46 == as_type<float>(0u));
                if (v45) {
                    v36 = 0u;
                }
            }
            auto v47 = (v36 == 1u);
            if (v47) {
                auto v51 = stats[v35].x;
                auto v50 = (v51 - v25);
                auto v48 = metal::fast::exp(v50);
                auto v49 = 0u;
                #pragma clang loop unroll(full)
                for (; v49 < 8u; v49 += 1u) {
                    auto v56 = (v35 * 256u);
                    auto v57 = (lane * 8u);
                    auto v55 = (v56 + v57);
                    auto v54 = (v55 + v49);
                    auto v53 = float(partial[v54]);
                    auto v58 = v49;
                    auto v60 = acc.values[v49];
                    auto v59 = metal::fma(v48, v53, v60);
                    acc.values[v58]=v59;
                }
            }
        }
        auto v62 = simd_sum(v9);
        v9 = v62;
    }
    auto v10 = 0u;
    #pragma clang loop unroll(full)
    for (; v10 < 8u; v10 += 1u) {
        auto v66 = (32u * lane);
        auto v65 = (v66 + simd);
        auto v67 = acc.values[v10];
        cross[v65]=v67;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v73 = (32u * simd);
        auto v72 = (v73 + lane);
        auto v71 = cross[v72];
        auto v70 = (v71 * v8);
        auto v64 = simd_sum(v70);
        auto v74 = (lane == 0u);
        if (v74) {
            auto v77 = (v7 * 256u);
            auto v78 = (simd * 8u);
            auto v76 = (v77 + v78);
            auto v75 = (v76 + v10);
            auto v79 = (v9 == as_type<float>(0u));
            if (v79) {
                out[v75]=half(v64);
            } else {
                auto v81 = (v64 / v9);
                out[v75]=half(v81);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

}
)msl";
inline constexpr char hc_down[] = R"msl(// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_fused.py.
#if !INJ
    const device uint* inject_w=down_w;
    const device half* inject_s=down_s;
    const device half* inject_b=down_b;
#endif

    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    static_assert(HC == 4 && H == 2048 && K == HC * H && R == 256 && R % ROWS_TG == 0, "Qwen4 HC layout");
    static_assert(8 <= NDG + INJ, "one stored strip per threadgroup");

threadgroup T xs[H]; threadgroup float npart[8]; float hidden[8], weights[8]; T mine=T(0);
    auto v5 = (gy / 4u);
    auto v6 = (gy % 4u);
    auto v13 = (v6 * 2048u);
    auto v7 = (v13 + t);
    auto v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 8u; v8 += 1u) {
        auto v15 = v8;
        auto v18 = (v8 * 256u);
        auto v17 = (v7 + v18);
        auto v16 = float(w[v17]);
        weights[v15]=v16;
    }
    auto v9 = as_type<float>(0u);
    v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 8u; v8 += 1u) {
        auto v24 = (row * 8192u);
        auto v23 = (v24 + v7);
        auto v25 = (v8 * 256u);
        auto v22 = (v23 + v25);
        auto v21 = float(x[v22]);
        hidden[v8]=v21;
        auto v27 = v9;
        auto v28 = (v21 * v21);
        v9 = (v27 + v28);
    }
    auto v10 = simd_sum(v9);
    auto v29 = (lane == 0u);
    if (v29) {
        npart[sg]=v10;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v11 = as_type<float>(0u);
    v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 8u; v8 += 1u) {
        auto v33 = v11;
        auto v34 = npart[v8];
        v11 = (v33 + v34);
    }
    auto v36 = (v11 / as_type<float>(1157627904u));
    auto v35 = (v36 + as_type<float>(897988541u));
    auto v12 = metal::rsqrt(v35);
    v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 8u; v8 += 1u) {
        auto v39 = (v8 * 256u);
        auto v38 = (t + v39);
        auto v42 = hidden[v8];
        auto v41 = (v42 * v12);
        auto v44 = weights[v8];
        auto v43 = (as_type<float>(1065353216u) + v44);
        auto v40 = (v41 * v43);
        xs[v38]=T(v40);
        auto v46 = (v8 == v5);
        if (v46) {
            mine=xs[v38];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {


    auto v11 = (8u * uint(RPS));
    auto v7 = (uint(R) / v11);
    auto v8 = (gy / 4u);
    auto v9 = (gy % 4u);
    auto v13 = (row * 4u);
    auto v12 = (v13 + v9);
    auto v10 = (v12 * 260u);
    auto v14 = (v8 < v7);
    if (v14) {
        auto v17 = (v8 * 8u);
        auto v16 = (v17 + sg);
        auto v15 = (v16 * uint(RPS));
        project_channels<BITS_D,GS_D,RPS,2*hc_pack_factor<BITS_D>()>(xs,parts+v10,v9,lane,v15,0,down_w,down_s,down_b);
    } else {
        auto v19 = (uint(INJ) == 1u);
        if (v19) {
            auto v20 = (sg < 4u);
            if (v20) {
                project_channels<BITS_I,GS_I,1,hc_pack_factor<BITS_I>()>(xs,parts+v10,v9,lane,sg,R,inject_w,inject_s,inject_b);
            }
        }
    }
    auto v22 = (v8 < 8u);
    if (v22) {
        auto v26 = (row * 8192u);
        auto v27 = (v9 * 2048u);
        auto v25 = (v26 + v27);
        auto v24 = (v25 + t);
        auto v28 = (v8 * 256u);
        auto v23 = (v24 + v28);
        xn[v23]=mine;
    }

    }
)msl";
inline constexpr char hc_up[] = R"msl(// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_projection.py.
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int CH = 2 * PF;
    constexpr int NC = R / CH;
    static_assert(HC == 4 && NO % 32 == 0 && TGS >= R && TGS % NC == 0,
                  "up tiles: four streams, whole simdgroups, whole chunk rows");

threadgroup T acts[R]; threadgroup float q[NO * (NC + 1)]; float xv[CH];
    auto v10 = (uint(PF) * 2u);
    auto v11 = (uint(R) / v10);
    auto v20 = (uint(NO) / 4u);
    auto v12 = (threadgroup_position_in_grid.y * v20);
    auto v13 = (thread_index_in_threadgroup % 4u);
    auto v21 = (thread_index_in_threadgroup / 4u);
    auto v14 = (v12 + v21);
    auto v15 = as_type<float>(0u);
    auto v22 = (thread_index_in_threadgroup < uint(NO));
    if (v22) {
        auto v26 = (threadgroup_position_in_grid.z * 8192u);
        auto v27 = (v13 * 2048u);
        auto v25 = (v26 + v27);
        auto v24 = (v25 + v14);
        auto v23 = float(xn[v24]);
        v15 = v23;
    }
    auto v28 = (threadgroup_position_in_grid.z * 4u);
    auto v16 = (v28 * 260u);
    auto v29 = (thread_index_in_threadgroup < 256u);
    if (v29) {
        auto v30 = (v16 + thread_index_in_threadgroup);
        auto v35 = parts[v30];
        auto v37 = (v30 + 260u);
        auto v36 = parts[v37];
        auto v34 = (v35 + v36);
        auto v39 = (v30 + 520u);
        auto v38 = parts[v39];
        auto v33 = (v34 + v38);
        auto v41 = (v30 + 780u);
        auto v40 = parts[v41];
        auto v32 = (v33 + v40);
        auto v31 = (v32 / as_type<float>(1082130432u));
        auto v44 = metal::exp(-v31);
        auto v43 = (as_type<float>(1065353216u) + v44);
        auto v42 = (v31 / v43);
        acts[thread_index_in_threadgroup]=T(v42);
    }
    auto v46 = (uint(INJ) == 1u);
    if (v46) {
        auto v47 = (threadgroup_position_in_grid.y == 0u);
        if (v47) {
            auto v48 = (thread_index_in_threadgroup < 4u);
            if (v48) {
                auto v51 = (v16 + 256u);
                auto v49 = (v51 + thread_index_in_threadgroup);
                auto v55 = parts[v49];
                auto v57 = (v49 + 260u);
                auto v56 = parts[v57];
                auto v54 = (v55 + v56);
                auto v59 = (v49 + 520u);
                auto v58 = parts[v59];
                auto v53 = (v54 + v58);
                auto v61 = (v49 + 780u);
                auto v60 = parts[v61];
                auto v52 = (v53 + v60);
                auto v50 = (v52 / as_type<float>(1082130432u));
                auto v63 = (threadgroup_position_in_grid.z * 4u);
                auto v62 = (v63 + thread_index_in_threadgroup);
                auto v66 = metal::exp(-v50);
                auto v65 = (as_type<float>(1065353216u) + v66);
                auto v64 = (as_type<float>(1073741824u) / v65);
                inj[v62]=T(v64);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v17 = (thread_index_in_threadgroup % v11);
    auto v18 = (v17 * v10);
    float sum=hc_load_vector_tg<T,CH,BITS_U>(acts+v18,xv);
    auto v19 = (thread_index_in_threadgroup / v11);
    while (v19 < uint(NO)) {
        auto v71 = (uint(NO) / 4u);
        auto v78 = (v19 / v71);
        auto v77 = (v78 * 2048u);
        auto v76 = (v77 + v12);
        auto v79 = (v19 % v71);
        auto v72 = (v76 + v79);
        auto v82 = (uint(R) * uint(BP));
        auto v81 = (v82 / uint(PF));
        auto v80 = (v72 * v81);
        auto v84 = (v18 * uint(BP));
        auto v83 = (v84 / uint(PF));
        auto v73 = (v80 + v83);
        auto v86 = (uint(R) / uint(GS_U));
        auto v85 = (v72 * v86);
        auto v87 = (v18 / uint(GS_U));
        auto v74 = (v85 + v87);
        auto v75 = hc_qdot<CH,BITS_U>((device const uchar*)up_w+v73,xv,float(up_s[v74]),float(up_b[v74]),sum);
        auto v90 = v19;
        auto v91 = (v11 + 1u);
        auto v89 = (v90 * v91);
        auto v88 = (v89 + v17);
        q[v88]=v75;
        auto v93 = v19;
        auto v94 = (uint(TGS) / v11);
        v19 = (v93 + v94);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v96 = (thread_index_in_threadgroup < uint(NO));
    if (v96) {
        auto v103 = (uint(NO) / 4u);
        auto v102 = (v13 * v103);
        auto v104 = (thread_index_in_threadgroup / 4u);
        auto v101 = (v102 + v104);
        auto v105 = (v11 + 1u);
        auto v97 = (v101 * v105);
        auto v98 = as_type<float>(0u);
        auto v99 = 0u;
        for (; v99 < v11; v99 += 1u) {
            auto v107 = v98;
            auto v109 = (v97 + v99);
            auto v108 = q[v109];
            v98 = (v107 + v108);
        }
        auto v112 = metal::exp(-v98);
        auto v111 = (as_type<float>(1065353216u) + v112);
        auto v110 = (as_type<float>(1065353216u) / v111);
        auto v100 = (v110 * v15);
        auto v113 = v100;
        auto v114 = simd_shuffle_down(v100,ushort(1u));
        v100 = (v113 + v114);
        auto v115 = v100;
        auto v116 = simd_shuffle_down(v100,ushort(2u));
        v100 = (v115 + v116);
        auto v117 = (v13 == 0u);
        if (v117) {
            auto v119 = (threadgroup_position_in_grid.z * 2048u);
            auto v118 = (v119 + v14);
            auto v120 = (v100 / as_type<float>(1082130432u));
            mixed[v118]=T(v120);
        }
    }

)msl";
inline std::string kv(unsigned packed){
    return R"msl(#define KV8 )msl" + std::to_string(packed) + R"msl(

    #include <metal_stdlib>
    using namespace metal;
    template<typename Value,typename Code,uint width>
    inline Value load_kv(device const half* row,uint i){
        Value value;


    auto v3 = (uint(KV8) == 1u);
    if (v3) {
        auto v6 = (i / uint(width));
        auto v5 = Value(reinterpret_cast<device const Code*>(row)[v6]);
        auto v9 = (i / 32u);
        auto v8 = (128u + v9);
        auto v7 = row[v8];
        auto v4 = (v5 * v7);
        value=v4;
    } else {
        auto v12 = (i / uint(width));
        auto v11 = reinterpret_cast<device const Value*>(row)[v12];
        value=v11;
    }

        return value;
    }
    inline half kv_read(device const half* row,uint i){return load_kv<half,char,1>(row,i);}
    inline half2 kv_pair(device const half* row,uint i){return load_kv<half2,char2,2>(row,i);}
)msl";
}
inline std::string lora(const std::string& weight, const std::string& mid, const std::string& column){
    return R"msl(#define Weight )msl" + weight + R"msl(
#define Mid )msl" + mid + R"msl(
)msl" + column + R"msl(

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Dims {uint m,n,k,parts;};
kernel void lora_column(device const half* x,device const Weight* a,device float* y,
                        constant Dims& d,uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[16];
    float sum=column_dot(x+row*d.k,a,d.k,d.m,lane,warp,partial);
    uint output_group=row,columns=d.m,width=1;
    constexpr uint expand=0;
    const device half* base=nullptr;
    using Store=Mid;


    auto v6 = (warp == 0u);
    if (v6) {
        auto v7 = (lane < width);
        if (v7) {
            auto v9 = (output_group * width);
            auto v8 = (v9 + lane);
            auto v10 = (v8 < columns);
            if (v10) {
                auto v11 = (expand == 1u);
                if (v11) {
                    auto v13 = base[v8];
                    auto v15 = sum;
                    auto v14 = half(v15);
                    auto v12 = (v13 + v14);
                    y[v8]=Store(v12);
                } else {
                    auto v17 = sum;
                    y[v8]=Store(v17);
                }
            }
        }
    }

}
kernel void lora_scalar(device const float* x,device const float* b,device const half* base,
                        device half* y,constant Dims& d,uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[16];
    float sum=column_dot(x+row*d.k,b,d.k,d.m,lane,warp,partial);
    uint output_group=row,columns=d.m,width=1;
    constexpr uint expand=1;
    using Store=half;


    auto v6 = (warp == 0u);
    if (v6) {
        auto v7 = (lane < width);
        if (v7) {
            auto v9 = (output_group * width);
            auto v8 = (v9 + lane);
            auto v10 = (v8 < columns);
            if (v10) {
                auto v11 = (expand == 1u);
                if (v11) {
                    auto v13 = base[v8];
                    auto v15 = sum;
                    auto v14 = half(v15);
                    auto v12 = (v13 + v14);
                    y[v8]=Store(v12);
                } else {
                    auto v17 = sum;
                    y[v8]=Store(v17);
                }
            }
        }
    }

}
template<typename T,typename W>
inline float vector_dot(device const T* x,device const W* w,constant Dims& d,
                        uint group,uint lane,uint warp,uint groups,threadgroup float* partial){


    auto v10 = (group * 4u);
    auto v11 = (lane % 4u);
    auto v6 = (v10 + v11);
    auto v7 = as_type<float>(0u);
    auto v12 = (warp * 32u);
    auto v14 = (lane / 4u);
    auto v13 = (v14 * 4u);
    auto v8 = (v12 + v13);
    while (v8 < d.k) {
        auto v16 = (v6 < d.n);
        if (v16) {
            auto v17 = 0u;
            #pragma clang loop unroll(full)
            for (; v17 < 4u; v17 += 1u) {
                auto v20 = (v8 + v17);
                auto v19 = (v20 < d.k);
                if (v19) {
                    auto v23 = (v8 + v17);
                    auto v22 = float(x[v23]);
                    auto v27 = (v8 + v17);
                    auto v26 = (v27 * d.n);
                    auto v25 = (v26 + v6);
                    auto v24 = float(w[v25]);
                    auto v21 = metal::fma(v22, v24, v7);
                    v7 = v21;
                }
            }
        }
        auto v28 = v8;
        auto v29 = (32u * groups);
        v8 = (v28 + v29);
    }
    auto v9 = 16u;
    while (true) {
        auto v30 = (v9 >= 4u);
        if (v30) {
            auto v31 = v7;
            auto v32 = simd_shuffle_down(v7,ushort(v9));
            v7 = (v31 + v32);
            v9 = (v9 / 2u);
        } else {
            break;
        }
    }
    auto v33 = (groups > 1u);
    if (v33) {
        auto v34 = (lane < 4u);
        if (v34) {
            auto v36 = (warp * 4u);
            auto v35 = (v36 + lane);
            partial[v35]=v7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v39 = (warp == 0u);
        if (v39) {
            auto v40 = (lane < 4u);
            if (v40) {
                v8 = 1u;
                for (; v8 < groups; v8 += 1u) {
                    auto v42 = v7;
                    auto v45 = (v8 * 4u);
                    auto v44 = (v45 + lane);
                    auto v43 = partial[v44];
                    v7 = (v42 + v43);
                }
            }
        }
    }
    return v7;

}
kernel void lora_vector(device const half* x,device const Weight* a,device float* y,
                       constant Dims& d,uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]],
                       uint groups [[simdgroups_per_threadgroup]]){
    threadgroup float partial[16];
    float sum=vector_dot(x,a,d,group,lane,warp,groups,partial);
    uint output_group=group,columns=d.n,width=4;
    constexpr uint expand=0;
    const device half* base=nullptr;
    using Store=Mid;


    auto v6 = (warp == 0u);
    if (v6) {
        auto v7 = (lane < width);
        if (v7) {
            auto v9 = (output_group * width);
            auto v8 = (v9 + lane);
            auto v10 = (v8 < columns);
            if (v10) {
                auto v11 = (expand == 1u);
                if (v11) {
                    auto v13 = base[v8];
                    auto v15 = sum;
                    auto v14 = half(v15);
                    auto v12 = (v13 + v14);
                    y[v8]=Store(v12);
                } else {
                    auto v17 = sum;
                    y[v8]=Store(v17);
                }
            }
        }
    }

}
kernel void lora_expand(device const float* x,device const float* b,device const half* base,
                        device half* y,constant Dims& d,uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]],
                       uint groups [[simdgroups_per_threadgroup]]){
    threadgroup float partial[16];
    float sum=vector_dot(x,b,d,group,lane,warp,groups,partial);
    uint output_group=group,columns=d.n,width=4;
    constexpr uint expand=1;
    using Store=half;


    auto v6 = (warp == 0u);
    if (v6) {
        auto v7 = (lane < width);
        if (v7) {
            auto v9 = (output_group * width);
            auto v8 = (v9 + lane);
            auto v10 = (v8 < columns);
            if (v10) {
                auto v11 = (expand == 1u);
                if (v11) {
                    auto v13 = base[v8];
                    auto v15 = sum;
                    auto v14 = half(v15);
                    auto v12 = (v13 + v14);
                    y[v8]=Store(v12);
                } else {
                    auto v17 = sum;
                    y[v8]=Store(v17);
                }
            }
        }
    }

}
template<typename X,typename W,bool expand>
inline void product(device const X* x,device const W* w,device float* mid,device const half* base,
                    device half* y,constant Dims& d,uint2 tile,uint lane){

float2 total=0; simdgroup_float8x8 lhs,rhs,acc;
    auto v15 = (tile.y * 8u);
    auto v17 = (lane & 16u);
    auto v16 = (v17 / 4u);
    auto v14 = (v15 + v16);
    auto v19 = (lane >> 1u);
    auto v18 = (v19 & 3u);
    auto v8 = (v14 + v18);
    auto v21 = (tile.x * 8u);
    auto v23 = (lane >> 1u);
    auto v22 = (v23 & 4u);
    auto v20 = (v21 + v22);
    auto v25 = (lane & 1u);
    auto v24 = (2u * v25);
    auto v9 = (v20 + v24);
    auto v27 = (d.k / d.parts);
    auto v26 = (v27 / 16u);
    auto v10 = (v26 * 16u);
    auto v11 = 0u;
    auto v28 = (d.parts == 1u);
    if (v28) {
        v11 = (d.k % 16u);
    }
    auto v30 = (v11 + 7u);
    auto v29 = (v30 / 8u);
    auto v12 = (v29 * 8u);
    auto v13 = 0u;
    for (; v13 < d.parts; v13 += 1u) {
        acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        auto v32 = v10;
        auto v36 = (v13 + 1u);
        auto v35 = (v36 == d.parts);
        if (v35) {
            auto v37 = (v13 * v10);
            v32 = (d.k - v37);
        }
        auto v33 = 0u;
        for (; v33 < v32; v33 += 8u) {
            auto v39 = (v13 * v10);
            auto v41 = (v33 < v11);
            if (v41) {
                auto v43 = (v39 + v32);
                auto v42 = (v43 - v11);
                v39 = (v42 + v33);
            } else {
                auto v44 = (v39 + v33);
                v39 = (v44 - v12);
            }
            auto v40 = 0u;
            #pragma clang loop unroll(full)
            for (; v40 < 2u; v40 += 1u) {
                auto v49 = v39;
                auto v50 = (v9 % 8u);
                auto v48 = (v49 + v50);
                auto v46 = (v48 + v40);
                auto v51 = v39;
                auto v52 = (v8 % 8u);
                auto v47 = (v51 + v52);
                lhs.thread_elements()[v40]=0.f;
                rhs.thread_elements()[v40]=0.f;
                auto v55 = (v8 < d.m);
                if (v55) {
                    auto v56 = (v46 < d.k);
                    if (v56) {
                        auto v57 = v40;
                        auto v59 = (v8 * d.k);
                        auto v58 = (v59 + v46);
                        lhs.thread_elements()[v57]=float(x[v58]);
                    }
                }
                auto v62 = (v9 + v40);
                auto v61 = (v62 < d.n);
                if (v61) {
                    auto v63 = (v47 < d.k);
                    if (v63) {
                        auto v64 = v40;
                        auto v67 = (v47 * d.n);
                        auto v66 = (v67 + v9);
                        auto v65 = (v66 + v40);
                        rhs.thread_elements()[v64]=float(w[v65]);
                    }
                }
            }
            simdgroup_multiply_accumulate(acc,lhs,rhs,acc);
        }
        auto v71 = total[0u];
        auto v72 = acc.thread_elements()[0u];
        auto v70 = (v71 + v72);
        total[0u]=v70;
        auto v75 = total[1u];
        auto v76 = acc.thread_elements()[1u];
        auto v74 = (v75 + v76);
        total[1u]=v74;
    }
    auto v78 = (v8 < d.m);
    if (v78) {
        auto v79 = 0u;
        #pragma clang loop unroll(full)
        for (; v79 < 2u; v79 += 1u) {
            auto v82 = (v9 + v79);
            auto v81 = (v82 < d.n);
            if (v81) {
                auto v85 = (v8 * d.n);
                auto v84 = (v85 + v9);
                auto v83 = (v84 + v79);
                auto v86 = (uint(expand) == 1u);
                if (v86) {
                    auto v88 = base[v83];
                    auto v90 = total[v79];
                    auto v89 = half(v90);
                    auto v87 = (v88 + v89);
                    y[v83]=v87;
                } else {
                    auto v92 = total[v79];
                    mid[v83]=float(Mid(v92));
                }
            }
        }
    }

}
kernel void lora_down(device const half* x,device const Weight* a,device float* mid,
                      constant Dims& d,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    product<half,Weight,false>(x,a,mid,nullptr,nullptr,d,tile,lane);
}
kernel void lora_up(device const float* x,device const float* b,device const half* base,device half* y,
                    constant Dims& d,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    product<float,float,true>(x,b,nullptr,base,y,d,tile,lane);
}
)msl";
}
inline constexpr char materialize[] = R"msl(#include <metal_stdlib>
using namespace metal;
kernel void materialize(device const uchar* x,device uchar* y,constant uint* d,
                    uint pos [[thread_position_in_grid]]){


    auto v1 = d[2u];
    auto v5 = (v1 == 0u);
    if (v5) {
        auto v7 = d[0u];
        auto v6 = (v7 == 0u);
        if (v6) {
            y[pos]=x[pos];
            return;
        }
    }
    auto v2 = 0u;
    auto v3 = pos;
    auto v4 = 0u;
    while (true) {
        auto v10 = v4;
        auto v11 = d[0u];
        auto v9 = (v10 < v11);
        if (v9) {
            auto v14 = (2u * v4);
            auto v13 = (3u + v14);
            auto v12 = d[v13];
            auto v15 = v2;
            auto v17 = (v3 % v12);
            auto v20 = (2u * v4);
            auto v19 = (4u + v20);
            auto v18 = d[v19];
            auto v16 = (v17 * v18);
            v2 = (v15 + v16);
            v3 = (v3 / v12);
            v4 = (v4 + 1u);
        } else {
            break;
        }
    }
    auto v21 = (v1 == 0u);
    if (v21) {
        auto v22 = d[1u];
        auto v23 = 0u;
        for (; v23 < v22; v23 += 1u) {
            auto v26 = (pos * v22);
            auto v25 = (v26 + v23);
            auto v28 = (v2 * v22);
            auto v27 = (v28 + v23);
            y[v25]=x[v27];
        }
    } else {
        auto v30 = (v1 == 1u);
        if (v30) {
            ((device float*)y)[pos]=float(((device const half*)x)[v2]);
        } else {
            ((device half*)y)[pos]=half(((device const float*)x)[v2]);
        }
    }

}
)msl";
inline std::string mix(unsigned down, unsigned up, unsigned injection, unsigned inject, const std::string& projection, unsigned outputs, unsigned threads, unsigned single_rows, const std::string& reduction, unsigned rows, const std::string& epilogue){
    return R"msl(// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
#define BITS_D )msl" + std::to_string(down) + R"msl(
#define BITS_U )msl" + std::to_string(up) + R"msl(
#define BITS_I )msl" + std::to_string(injection) + R"msl(
#define INJ )msl" + std::to_string(inject) + R"msl(
#include <metal_stdlib>
)msl" + projection + R"msl(
constant constexpr int NO=)msl" + std::to_string(outputs) + R"msl(,TGS=)msl" + std::to_string(threads) + R"msl(;

using T=half;
constant constexpr int K=8192,H=2048,R=256,HC=4;
constant constexpr int GS_D=64,GS_I=GS_D,GS_U=GS_D;
template<int BITS,int GS,int OUT,int VPT>
inline void project_channels(threadgroup const T* xs,device float* pp,uint s,uint lane,
                             uint first,uint destination,device const uint* weights,
                             device const T* sp,device const T* bp){
    const device uchar* wq=(const device uchar*)weights;

float result[OUT]={0.0f}; float xv[VPT];
    auto v8 = (lane * uint(VPT));
    while (v8 < 2048u) {
        auto v11 = hc_load_vector_tg<T,VPT,BITS>(xs+v8,xv);
        auto v12 = 0u;
        for (; v12 < uint(OUT); v12 += 1u) {
            auto v17 = (first + v12);
            auto v16 = (v17 * 8192u);
            auto v18 = (s * 2048u);
            auto v15 = (v16 + v18);
            auto v14 = (v15 + v8);
            auto v19 = v12;
            auto v21 = result[v12];
            auto v24 = (v14 * uint(BITS));
            auto v23 = (v24 / 8u);
            auto v25 = (v14 / uint(GS));
            auto v22 = hc_qdot<VPT,BITS>(wq+v23,xv,float(sp[v25]),float(bp[v25]),v11);
            auto v20 = (v21 + v22);
            result[v19]=v20;
        }
        auto v27 = v8;
        auto v28 = (uint(VPT) * 32u);
        v8 = (v27 + v28);
    }
    auto v9 = 0u;
    for (; v9 < uint(OUT); v9 += 1u) {
        auto v31 = result[v9];
        auto v30 = simd_sum(v31);
        auto v32 = (lane == 0u);
        if (v32) {
            auto v34 = (destination + first);
            auto v33 = (v34 + v9);
            pp[v33]=v30;
        }
    }

}
kernel void hc_down_single(device const half* x,device const half* w,
                       device const uint* down_w,device const half* down_s,device const half* down_b,
                       device half* xn,device float* parts,
#if INJ
                       device const uint* inject_w,device const half* inject_s,device const half* inject_b,
#endif
                       uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                       uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
                       uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                       uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
    constexpr int RPS=)msl" + std::to_string(single_rows) + R"msl(;
)msl" + reduction + R"msl(
}
kernel void hc_down(device const half* x,device const half* w,
                       device const uint* down_w,device const half* down_s,device const half* down_b,
                       device half* xn,device float* parts,
#if INJ
                       device const uint* inject_w,device const half* inject_s,device const half* inject_b,
#endif
                       uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                       uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
                       uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                       uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
    constexpr int RPS=)msl" + std::to_string(rows) + R"msl(;
)msl" + reduction + R"msl(
}

kernel void hc_up(device const half* xn,device const float* parts,
                     device const uint* up_w,device const half* up_s,device const half* up_b,
                     device half* mixed,
#if INJ
                     device half* inj,
#endif
                     uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                     uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
#if !INJ
    device half* inj=mixed;
#endif

)msl" + epilogue + R"msl(
}
)msl";
}
inline constexpr char projection_math[] = R"msl(// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.

using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {


    auto v2 = (32u / uint(bits));
    auto v3 = (uint(bits) == 3u);
    if (v3) {
        v2 = 8u;
    }
    auto v4 = (uint(bits) == 5u);
    if (v4) {
        v2 = 8u;
    }
    auto v5 = (uint(bits) == 6u);
    if (v5) {
        v2 = 4u;
    }
    auto v1 = v2;
    return v1;

}

template <int bits>
inline constexpr short hc_bytes_per_pack() {


    auto v2 = 3u;
    auto v5 = (uint(bits) - 1u);
    auto v4 = (uint(bits) & v5);
    auto v3 = (v4 == 0u);
    if (v3) {
        v2 = 4u;
    }
    auto v6 = (uint(bits) == 5u);
    if (v6) {
        v2 = 5u;
    }
    auto v1 = v2;
    return v1;

}

template <typename T, int N, int bits>
inline float hc_load_vector(const device T* x, thread float* xt) {


    auto v2 = 4u;
    auto v6 = (uint(bits) == 3u);
    if (v6) {
        v2 = 8u;
    }
    auto v7 = (uint(bits) == 5u);
    if (v7) {
        v2 = 8u;
    }
    auto v3 = 8u;
    auto v8 = (uint(bits) == 4u);
    if (v8) {
        v3 = 16u;
    }
    auto v4 = as_type<float>(0u);
    auto v5 = 0u;
    #pragma clang loop unroll(full)
    while (v5 < uint(N)) {
        auto v10 = (uint(bits) == 8u);
        if (v10) {
            auto v11 = float(x[v5]);
            v4 = (v4 + v11);
            xt[v5]=v11;
            v5 = (v5 + 1u);
        } else {
            auto v13 = as_type<float>(0u);
            auto v14 = 0u;
            for (; v14 < v2; v14 += 1u) {
                auto v17 = (v5 + v14);
                auto v16 = float(x[v17]);
                v13 = (v13 + v16);
                auto v18 = (v5 + v14);
                auto v23 = (v14 * uint(bits));
                auto v22 = (v23 % v3);
                auto v21 = (1u << v22);
                auto v20 = float(v21);
                auto v19 = (v16 / v20);
                xt[v18]=v19;
            }
            v4 = (v4 + v13);
            v5 = (v5 + v2);
        }
    }
    return v4;

}

template <int N, int bits>
inline float hc_qdot(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {


    auto v3 = as_type<float>(0u);
    auto v6 = (1u << uint(bits));
    auto v4 = (v6 - 1u);
    auto v5 = 0u;
    #pragma clang loop unroll(full)
    while (v5 < uint(N)) {
        auto v8 = (uint(bits) == 8u);
        if (v8) {
            auto v9 = v3;
            auto v11 = xt[v5];
            auto v13 = uint(w[v5]);
            auto v12 = float(v13);
            auto v10 = (v11 * v12);
            v3 = (v9 + v10);
            v5 = (v5 + 1u);
        } else {
            auto v14 = (uint(bits) == 6u);
            if (v14) {
                auto v21 = (v5 / 4u);
                auto v15 = (v21 * 3u);
                auto v16 = uint(w[v15]);
                auto v22 = (v15 + 1u);
                auto v17 = uint(w[v22]);
                auto v23 = (v15 + 2u);
                auto v18 = uint(w[v23]);
                auto v24 = (v5 + 1u);
                auto v19 = xt[v24];
                auto v25 = (v5 + 2u);
                auto v20 = xt[v25];
                auto v26 = v3;
                auto v28 = xt[v5];
                auto v30 = (v16 & 63u);
                auto v29 = float(v30);
                auto v27 = (v28 * v29);
                v3 = (v26 + v27);
                auto v31 = v3;
                auto v34 = (v16 & 192u);
                auto v33 = float(v34);
                auto v32 = (v19 * v33);
                v3 = (v31 + v32);
                auto v35 = v3;
                auto v37 = (v19 * as_type<float>(1132462080u));
                auto v39 = (v17 & 15u);
                auto v38 = float(v39);
                auto v36 = (v37 * v38);
                v3 = (v35 + v36);
                auto v40 = v3;
                auto v43 = (v17 & 240u);
                auto v42 = float(v43);
                auto v41 = (v20 * v42);
                v3 = (v40 + v41);
                auto v44 = v3;
                auto v46 = (v20 * as_type<float>(1132462080u));
                auto v48 = (v18 & 3u);
                auto v47 = float(v48);
                auto v45 = (v46 * v47);
                v3 = (v44 + v45);
                auto v49 = v3;
                auto v52 = (v5 + 3u);
                auto v51 = xt[v52];
                auto v54 = (v18 & 252u);
                auto v53 = float(v54);
                auto v50 = (v51 * v53);
                v3 = (v49 + v50);
                v5 = (v5 + 4u);
            } else {
                auto v55 = (uint(bits) == 4u);
                if (v55) {
                    auto v61 = (v5 / 4u);
                    auto v56 = uint(((device const ushort*)w)[v61]);
                    auto v62 = xt[v5];
                    auto v64 = (v56 & 15u);
                    auto v63 = float(v64);
                    auto v57 = (v62 * v63);
                    auto v66 = (v5 + 1u);
                    auto v65 = xt[v66];
                    auto v68 = (v56 & 240u);
                    auto v67 = float(v68);
                    auto v58 = (v65 * v67);
                    auto v70 = (v5 + 2u);
                    auto v69 = xt[v70];
                    auto v72 = (v56 & 3840u);
                    auto v71 = float(v72);
                    auto v59 = (v69 * v71);
                    auto v74 = (v5 + 3u);
                    auto v73 = xt[v74];
                    auto v76 = (v56 & 61440u);
                    auto v75 = float(v76);
                    auto v60 = (v73 * v75);
                    auto v77 = v3;
                    auto v80 = (v57 + v58);
                    auto v79 = (v80 + v59);
                    auto v78 = (v79 + v60);
                    v3 = (v77 + v78);
                    v5 = (v5 + 4u);
                } else {
                    auto v81 = (uint(bits) == 2u);
                    if (v81) {
                        auto v87 = (v5 / 4u);
                        auto v82 = uint(w[v87]);
                        auto v88 = xt[v5];
                        auto v90 = (v82 & 3u);
                        auto v89 = float(v90);
                        auto v83 = (v88 * v89);
                        auto v92 = (v5 + 1u);
                        auto v91 = xt[v92];
                        auto v94 = (v82 & 12u);
                        auto v93 = float(v94);
                        auto v84 = (v91 * v93);
                        auto v96 = (v5 + 2u);
                        auto v95 = xt[v96];
                        auto v98 = (v82 & 48u);
                        auto v97 = float(v98);
                        auto v85 = (v95 * v97);
                        auto v100 = (v5 + 3u);
                        auto v99 = xt[v100];
                        auto v102 = (v82 & 192u);
                        auto v101 = float(v102);
                        auto v86 = (v99 * v101);
                        auto v103 = v3;
                        auto v106 = (v83 + v84);
                        auto v105 = (v106 + v85);
                        auto v104 = (v105 + v86);
                        v3 = (v103 + v104);
                        v5 = (v5 + 4u);
                    } else {
                        auto v110 = (v5 * uint(bits));
                        auto v107 = (v110 / 8u);
                        auto v111 = (v5 * uint(bits));
                        auto v108 = (v111 % 8u);
                        auto v109 = xt[v5];
                        auto v112 = v3;
                        auto v116 = uint(w[v107]);
                        auto v117 = (v4 << v108);
                        auto v115 = (v116 & v117);
                        auto v114 = float(v115);
                        auto v113 = (v109 * v114);
                        v3 = (v112 + v113);
                        auto v119 = (v108 + uint(bits));
                        auto v118 = (v119 > 8u);
                        if (v118) {
                            auto v122 = (v107 + 1u);
                            auto v121 = uint(w[v122]);
                            auto v124 = (8u - v108);
                            auto v123 = (v4 >> v124);
                            auto v120 = (v121 & v123);
                            auto v125 = v3;
                            auto v127 = (v109 * as_type<float>(1132462080u));
                            auto v128 = float(v120);
                            auto v126 = (v127 * v128);
                            v3 = (v125 + v126);
                        }
                        v5 = (v5 + 1u);
                    }
                }
            }
        }
    }
    auto v129 = scale;
    auto v130 = v3;
    auto v132 = sum;
    auto v133 = bias;
    auto v131 = (v132 * v133);
    auto v2 = metal::fma(v129, v130, v131);
    return v2;

}

template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {


    auto v2 = 4u;
    auto v6 = (uint(bits) == 3u);
    if (v6) {
        v2 = 8u;
    }
    auto v7 = (uint(bits) == 5u);
    if (v7) {
        v2 = 8u;
    }
    auto v3 = 8u;
    auto v8 = (uint(bits) == 4u);
    if (v8) {
        v3 = 16u;
    }
    auto v4 = as_type<float>(0u);
    auto v5 = 0u;
    #pragma clang loop unroll(full)
    while (v5 < uint(N)) {
        auto v10 = (uint(bits) == 8u);
        if (v10) {
            auto v11 = float(x[v5]);
            v4 = (v4 + v11);
            xt[v5]=v11;
            v5 = (v5 + 1u);
        } else {
            auto v13 = as_type<float>(0u);
            auto v14 = 0u;
            for (; v14 < v2; v14 += 1u) {
                auto v17 = (v5 + v14);
                auto v16 = float(x[v17]);
                v13 = (v13 + v16);
                auto v18 = (v5 + v14);
                auto v23 = (v14 * uint(bits));
                auto v22 = (v23 % v3);
                auto v21 = (1u << v22);
                auto v20 = float(v21);
                auto v19 = (v16 / v20);
                xt[v18]=v19;
            }
            v4 = (v4 + v13);
            v5 = (v5 + v2);
        }
    }
    return v4;

}
)msl";
inline constexpr char prompt_attention[] = R"msl(#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Dims {uint rows,length,value_head,value_row,masked;};
template<bool scores>
inline void product(device const half* x,device const half* weights,device half* y,
                    constant Dims& d,uint3 tile,uint lane,device const bool* mask=nullptr){

auto zero=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 acc[4]={zero,zero,zero,zero};
    simdgroup_half8x8 lhs[2],rhs[2];
    auto v23 = (tile.y * 16u);
    auto v25 = (lane & 16u);
    auto v24 = (v25 / 4u);
    auto v22 = (v23 + v24);
    auto v27 = (lane / 2u);
    auto v26 = (v27 & 3u);
    auto v11 = (v22 + v26);
    auto v29 = (tile.x * 16u);
    auto v31 = (lane / 2u);
    auto v30 = (v31 & 4u);
    auto v28 = (v29 + v30);
    auto v33 = (lane & 1u);
    auto v32 = (2u * v33);
    auto v12 = (v28 + v32);
    auto v13 = d.length;
    auto v14 = 256u;
    auto v15 = d.value_head;
    auto v16 = d.value_row;
    auto v34 = (uint(scores) != 0u);
    if (v34) {
        v13 = 256u;
        v14 = d.length;
        v16 = 256u;
        auto v35 = (uint(KV8) != 0u);
        if (v35) {
            v16 = 136u;
        }
        v15 = (d.length * v16);
    }
    auto v36 = (tile.z / 8u);
    auto v17 = (v36 * v15);
    auto v37 = (v13 / 16u);
    auto v18 = (v37 * 16u);
    auto v19 = 0u;
    auto v38 = (v18 != v13);
    if (v38) {
        v19 = 16u;
    }
    auto v20 = (v18 + v19);
    auto v39 = ((scores ? uint(mask!=nullptr) : d.masked) == 0u);
    if (v39) {
        auto v41 = (d.length - d.rows);
        auto v43 = (tile.y + 1u);
        auto v42 = (v43 * 16u);
        auto v40 = (v41 + v42);
        auto v44 = (uint(scores) != 0u);
        if (v44) {
            auto v46 = (tile.x * 16u);
            auto v45 = (v46 >= v40);
            if (v45) {
                v20 = 0u;
            }
        } else {
            auto v47 = (v40 <= v18);
            if (v47) {
                v19 = 0u;
                v20 = v40;
            }
        }
    }
    auto v21 = 0u;
    for (; v21 < v20; v21 += 8u) {
        auto v49 = (v21 - v19);
        auto v51 = (v21 < v19);
        if (v51) {
            v49 = (v18 + v21);
        }
        auto v50 = 0u;
        #pragma clang loop unroll(full)
        for (; v50 < 2u; v50 += 1u) {
            auto v57 = v49;
            auto v58 = (v12 % 8u);
            auto v56 = (v57 + v58);
            auto v53 = (v56 + v50);
            auto v59 = v49;
            auto v60 = (v11 % 8u);
            auto v54 = (v59 + v60);
            auto v55 = 0u;
            #pragma clang loop unroll(full)
            for (; v55 < 2u; v55 += 1u) {
                auto v64 = (8u * v55);
                auto v62 = (v11 + v64);
                auto v66 = (8u * v55);
                auto v65 = (v12 + v66);
                auto v63 = (v65 + v50);
                lhs[v55].thread_elements()[v50]=0.h;
                auto v68 = (v53 < v13);
                if (v68) {
                    auto v69 = (v62 < d.rows);
                    if (v69) {
                        auto v73 = (tile.z * d.rows);
                        auto v72 = (v73 + v62);
                        auto v71 = (v72 * v13);
                        auto v70 = (v71 + v53);
                        auto v74 = (uint(scores) != 0u);
                        if (v74) {
                            lhs[v55].thread_elements()[v50]=x[v70]*half(as_type<float>(1031798784u));
                        } else {
                            lhs[v55].thread_elements()[v50]=x[v70];
                        }
                    }
                }
                rhs[v55].thread_elements()[v50]=0.h;
                auto v78 = (uint(scores) != 0u);
                if (v78) {
                    auto v79 = (v63 < v14);
                    if (v79) {
                        auto v80 = v55;
                        auto v81 = v50;
                        auto v83 = (v63 * v16);
                        auto v82 = (v17 + v83);
                        rhs[v80].thread_elements()[v81]=kv_read(weights+v82,v54);
                    }
                } else {
                    auto v85 = (v54 < v13);
                    if (v85) {
                        auto v86 = v55;
                        auto v87 = v50;
                        auto v89 = (v54 * v16);
                        auto v88 = (v17 + v89);
                        rhs[v86].thread_elements()[v87]=kv_read(weights+v88,v63);
                    }
                }
            }
        }
        simdgroup_multiply_accumulate(acc[0u],lhs[0u],rhs[0u],acc[0u]);
        simdgroup_multiply_accumulate(acc[1u],lhs[0u],rhs[1u],acc[1u]);
        simdgroup_multiply_accumulate(acc[2u],lhs[1u],rhs[0u],acc[2u]);
        simdgroup_multiply_accumulate(acc[3u],lhs[1u],rhs[1u],acc[3u]);
    }
    v21 = 0u;
    #pragma clang loop unroll(full)
    for (; v21 < 2u; v21 += 1u) {
        auto v97 = (v21 * 8u);
        auto v96 = (v11 + v97);
        auto v98 = (v96 < d.rows);
        if (v98) {
            auto v99 = 0u;
            #pragma clang loop unroll(full)
            for (; v99 < 2u; v99 += 1u) {
                auto v101 = 0u;
                #pragma clang loop unroll(full)
                for (; v101 < 2u; v101 += 1u) {
                    auto v104 = (v12 + v99);
                    auto v105 = (v101 * 8u);
                    auto v103 = (v104 + v105);
                    auto v106 = (v103 < v14);
                    if (v106) {
                        auto v109 = (v96 * v14);
                        auto v107 = (v109 + v103);
                        auto v111 = (v21 * 2u);
                        auto v110 = (v111 + v101);
                        auto v108 = acc[v110].thread_elements()[v99];
                        auto v112 = (uint(scores) != 0u);
                        if (v112) {
                            auto v113 = 0u;
                            auto v114 = ((scores ? uint(mask!=nullptr) : d.masked) == 1u);
                            if (v114) {
                                auto v115 = uint(mask[v107]);
                                v113 = v115;
                            } else {
                                auto v118 = (d.length - d.rows);
                                auto v117 = (v118 + v96);
                                auto v116 = (v103 <= v117);
                                if (v116) {
                                    v113 = 1u;
                                }
                            }
                            auto v119 = (v113 == 0u);
                            if (v119) {
                                auto v120 = -INFINITY;
                                v108 = v120;
                            }
                        }
                        auto v123 = (tile.z * d.rows);
                        auto v122 = (v123 * v14);
                        auto v121 = (v122 + v107);
                        y[v121]=half(v108);
                    }
                }
            }
        }
    }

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

threadgroup float scratch[32]; float values[4];
    auto v12 = (row * d.length);
    auto v13 = (tid * 4u);
    auto v6 = (v12 + v13);
    auto v7 = -FLT_MAX;
    auto v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 4u; v8 += 1u) {
        auto v15 = -INFINITY;
        auto v18 = (tid * 4u);
        auto v17 = (v18 + v8);
        auto v16 = (v17 < d.length);
        if (v16) {
            auto v20 = (v6 + v8);
            auto v19 = float(scores[v20]);
            v15 = v19;
        }
        values[v8]=float(v15);
        auto v22 = max(v7,v15);
        v7 = v22;
    }
    auto v23 = simd_max(v7);
    v7 = v23;
    auto v24 = (lane == 0u);
    if (v24) {
        scratch[warp]=float(v7);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v9 = -FLT_MAX;
    auto v27 = (lane < count);
    if (v27) {
        auto v28 = float(scratch[lane]);
        v9 = v28;
    }
    auto v29 = simd_max(v9);
    v7 = v29;
    auto v10 = as_type<float>(0u);
    v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 4u; v8 += 1u) {
        auto v33 = float(values[v8]);
        auto v32 = (v33 - v7);
        auto v31 = metal::fast::exp(v32);
        values[v8]=float(v31);
        v10 = (v10 + v31);
    }
    auto v35 = simd_sum(v10);
    v10 = v35;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v37 = (lane == 0u);
    if (v37) {
        scratch[warp]=float(v10);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v9 = as_type<float>(0u);
    auto v40 = (lane < count);
    if (v40) {
        auto v41 = float(scratch[lane]);
        v9 = v41;
    }
    auto v42 = simd_sum(v9);
    auto v11 = (as_type<float>(1065353216u) / v42);
    v8 = 0u;
    #pragma clang loop unroll(full)
    for (; v8 < 4u; v8 += 1u) {
        auto v46 = (tid * 4u);
        auto v45 = (v46 + v8);
        auto v44 = (v45 < d.length);
        if (v44) {
            auto v47 = (v6 + v8);
            auto v49 = float(values[v8]);
            auto v48 = (v49 * v11);
            prob[v47]=half(v48);
        }
    }

}
kernel void long_prob(device const half* scores,constant Dims& d,device half* prob,
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){

threadgroup float2 sums[32]; float values[4];
    auto v5 = (row * d.length);
    auto v6 = -FLT_MAX;
    auto v7 = as_type<float>(0u);
    auto v8 = (tid * 4u);
    for (; v8 < d.length; v8 += 4096u) {
        auto v13 = v6;
        auto v14 = 0u;
        #pragma clang loop unroll(full)
        for (; v14 < 4u; v14 += 1u) {
            auto v16 = -INFINITY;
            auto v18 = (v8 + v14);
            auto v17 = (v18 < d.length);
            if (v17) {
                auto v21 = (v5 + v8);
                auto v20 = (v21 + v14);
                auto v19 = float(scores[v20]);
                v16 = v19;
            }
            values[v14]=float(v16);
            auto v23 = max(v13,v16);
            v13 = v23;
        }
        auto v24 = v7;
        auto v26 = (v6 - v13);
        auto v25 = metal::fast::exp(v26);
        v7 = (v24 * v25);
        v14 = 0u;
        #pragma clang loop unroll(full)
        for (; v14 < 4u; v14 += 1u) {
            auto v28 = v7;
            auto v31 = float(values[v14]);
            auto v30 = (v31 - v13);
            auto v29 = metal::fast::exp(v30);
            v7 = (v28 + v29);
        }
        auto v32 = v13;
        v6 = v32;
    }
    auto v9 = simd_max(v6);
    auto v34 = v7;
    auto v36 = (v6 - v9);
    auto v35 = metal::fast::exp(v36);
    auto v33 = (v34 * v35);
    auto v10 = simd_sum(v33);
    auto v37 = (lane == 0u);
    if (v37) {
        sums[warp]=float2(v9,v10);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v41 = sums[lane].x;
    auto v40 = simd_max(v41);
    v6 = v40;
    auto v44 = sums[lane].y;
    auto v47 = sums[lane].x;
    auto v46 = (v47 - v6);
    auto v45 = metal::fast::exp(v46);
    auto v43 = (v44 * v45);
    auto v42 = simd_sum(v43);
    auto v11 = (as_type<float>(1065353216u) / v42);
    v8 = (tid * 4u);
    for (; v8 < d.length; v8 += 4096u) {
        auto v49 = 0u;
        #pragma clang loop unroll(full)
        for (; v49 < 4u; v49 += 1u) {
            auto v52 = (v8 + v49);
            auto v51 = (v52 < d.length);
            if (v51) {
                auto v54 = (v5 + v8);
                auto v53 = (v54 + v49);
                auto v58 = float(scores[v53]);
                auto v57 = (v58 - v6);
                auto v56 = metal::fast::exp(v57);
                auto v55 = (v56 * v11);
                prob[v53]=half(v55);
            }
        }
    }

}
)msl";
inline constexpr char prompt_sum[] = R"msl(inline half finish_sum(half x){
#ifdef HC_ACTIVATE
    return hc_epilogue(x);
#else
    return x;
#endif
}
kernel void prompt_sum(device const float* partials,constant Dims& d,
    device half* y,uint i [[thread_position_in_grid]]){


    auto v4 = (d.m * d.n);
    auto v7 = (i >= v4);
    if (v7) {
        return;
    }
    auto v5 = as_type<float>(0u);
    auto v6 = 0u;
    for (; v6 < d.parts; v6 += 1u) {
        auto v9 = v5;
        auto v12 = (v6 * v4);
        auto v11 = (v12 + i);
        auto v10 = float(partials[v11]);
        v5 = (v9 + v10);
    }
    y[i]=finish_sum(half(v5));

}
)msl";
inline std::string recover_state(unsigned count){
    return R"msl(#include <metal_stdlib>
using namespace metal;
constant constexpr uint keep=)msl" + std::to_string(count) + R"msl(;
        kernel void recover_state(device const float* initial,device const half* k,device const float* decay,
            device const float* factors,device float* states,uint index [[thread_position_in_grid]]){


    auto v2 = (index / 128u);
    auto v3 = (v2 / 128u);
    auto v4 = initial[index];
    auto v5 = 0u;
    for (; v5 < keep; v5 += 1u) {
        auto v9 = (v5 * 32u);
        auto v7 = (v9 + v3);
        auto v11 = (v7 / 2u);
        auto v10 = (v11 * 128u);
        auto v12 = (index % 128u);
        auto v8 = (v10 + v12);
        auto v16 = (v5 * 4096u);
        auto v15 = (v16 + v2);
        auto v14 = factors[v15];
        auto v17 = float(k[v8]);
        auto v19 = v4;
        auto v20 = decay[v7];
        auto v18 = (v19 * v20);
        auto v13 = metal::fma(v14, v17, v18);
        v4 = v13;
    }
    states[index] = v4;

}
)msl";
}
inline constexpr char sigmoid[] = R"msl(using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U gabbro_mlx_sigmoid(U x) {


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
)msl";
inline std::string split_attention(unsigned block){
    return R"msl(#define BLOCK )msl" + std::to_string(block) + R"msl(

        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        struct Dims {uint n,len,span,parts,kh,ks,vh,vs;};
        kernel void split_qkv(device const half* q,device const half* k,device const half* v,
            constant Dims& d,device float* partials,device float2* stats,
            uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint warp [[simdgroup_index_in_threadgroup]]){

threadgroup half cache[BLOCK*264];
    threadgroup float2 exchange[256*BLOCK/8];
    float2 result[16],score[BLOCK/8];
    simdgroup_float8x8 dot,acc,a;
    simdgroup_half8x8 left,right,b;
    auto v31 = M_LOG2E_F;
    auto v13 = (v31 / as_type<float>(1098907648u));
    auto v14 = (warp % 2u);
    auto v15 = (warp / 2u);
    auto v32 = (warp * 32u);
    auto v16 = (v32 + lane);
    auto v34 = (lane & 16u);
    auto v33 = (v34 / 4u);
    auto v36 = (lane / 2u);
    auto v35 = (v36 & 3u);
    auto v17 = (v33 + v35);
    auto v38 = (lane / 2u);
    auto v37 = (v38 & 4u);
    auto v40 = (lane & 1u);
    auto v39 = (2u * v40);
    auto v18 = (v37 + v39);
    auto v41 = (tile.y * 4u);
    auto v19 = (v41 + v15);
    auto v20 = (tile.x * d.span);
    auto v42 = (d.len - d.n);
    auto v21 = (v42 + v17);
    auto v22 = v17;
    auto v43 = (v22 >= d.n);
    if (v43) {
        v22 = (d.n - 1u);
    }
    auto v44 = (v14 * 128u);
    auto v23 = (v18 + v44);
    auto v47 = (v19 * d.n);
    auto v46 = (v47 + v22);
    auto v45 = (v46 * 256u);
    auto v24 = (v45 + v23);
    auto v25 = 0u;
    #pragma clang loop unroll(full)
    for (; v25 < 16u; v25 += 1u) {
        result[v25]=0.f;
    }
    auto v26 = -FLT_MAX;
    auto v27 = as_type<float>(0u);
    auto v28 = v20;
    auto v29 = (v20 + d.span);
    auto v50 = (v29 > d.len);
    if (v50) {
        v29 = d.len;
    }
    while (v28 < v29) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v52 = warp;
        for (; v52 < uint(BLOCK); v52 += 8u) {
            v25 = (lane * 8u);
            while (true) {
                auto v60 = v25;
                auto v62 = (lane * 8u);
                auto v61 = (v62 + 8u);
                auto v59 = (v60 < v61);
                if (v59) {
                    auto v64 = (v52 * 264u);
                    auto v63 = (v64 + v25);
                    auto v66 = (v28 + v52);
                    auto v65 = (v66 < d.len);
                    if (v65) {
                        auto v70 = (v19 / 8u);
                        auto v69 = (v70 * d.kh);
                        auto v72 = (v28 + v52);
                        auto v71 = (v72 * d.ks);
                        auto v68 = (v69 + v71);
                        auto v67 = (v68 + v25);
                        *(threadgroup half4*)(cache+v63)=*(device const half4*)(k+v67);
                    } else {
                        *(threadgroup half4*)(cache+v63)=half4(0);
                    }
                    v25 = (v25 + 4u);
                } else {
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = 0u;
        while (true) {
            auto v77 = v53;
            auto v78 = (uint(BLOCK) / 8u);
            auto v76 = (v77 < v78);
            if (v76) {
                dot=make_filled_simdgroup_matrix<float,8,8>(0.f);
                v25 = 0u;
                #pragma clang loop unroll(full)
                for (; v25 < 128u; v25 += 8u) {
                    auto v82 = (v24 + v25);
                    reinterpret_cast<thread half2&>(left.thread_elements())=*(device const half2*)(q+v82);
                    auto v81 = 0u;
                    #pragma clang loop unroll(full)
                    for (; v81 < 2u; v81 += 1u) {
                        auto v85 = v81;
                        auto v92 = (8u * v53);
                        auto v91 = (v92 + v18);
                        auto v90 = (v91 + v81);
                        auto v89 = (v90 * 264u);
                        auto v88 = (v89 + v25);
                        auto v87 = (v88 + v17);
                        auto v93 = (v14 * 128u);
                        auto v86 = (v87 + v93);
                        right.thread_elements()[v85]=cache[v86];
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(dot,left,right,dot);
                }
                auto v98 = (v53 * 256u);
                auto v97 = (v98 + v16);
                exchange[v97]=reinterpret_cast<thread float2&>(dot.thread_elements());
                v53 = (v53 + 1u);
            } else {
                break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v54 = v26;
        v53 = 0u;
        while (true) {
            auto v102 = v53;
            auto v103 = (uint(BLOCK) / 8u);
            auto v101 = (v102 < v103);
            if (v101) {
                auto v104 = 0u;
                #pragma clang loop unroll(full)
                for (; v104 < 2u; v104 += 1u) {
                    auto v109 = (v53 * 256u);
                    auto v110 = (v15 * 64u);
                    auto v108 = (v109 + v110);
                    auto v106 = (v108 + lane);
                    auto v112 = exchange[v106][v104];
                    auto v114 = (v106 + 32u);
                    auto v113 = exchange[v114][v104];
                    auto v111 = (v112 + v113);
                    auto v107 = (v111 * v13);
                    auto v119 = v28;
                    auto v120 = (8u * v53);
                    auto v118 = (v119 + v120);
                    auto v117 = (v118 + v18);
                    auto v116 = (v117 + v104);
                    auto v115 = (v116 > v21);
                    if (v115) {
                        auto v121 = -FLT_MAX;
                        v107 = v121;
                    }
                    score[v53][v104]=v107;
                }
                auto v124 = v54;
                auto v126 = score[v53][0u];
                auto v127 = score[v53][1u];
                auto v125 = max(v126,v127);
                auto v123 = max(v124,v125);
                v54 = v123;
                v53 = (v53 + 1u);
            } else {
                break;
            }
        }
        v52 = warp;
        for (; v52 < uint(BLOCK); v52 += 8u) {
            v25 = (lane * 8u);
            while (true) {
                auto v130 = v25;
                auto v132 = (lane * 8u);
                auto v131 = (v132 + 8u);
                auto v129 = (v130 < v131);
                if (v129) {
                    auto v134 = (v52 * 264u);
                    auto v133 = (v134 + v25);
                    auto v136 = (v28 + v52);
                    auto v135 = (v136 < d.len);
                    if (v135) {
                        auto v140 = (v19 / 8u);
                        auto v139 = (v140 * d.vh);
                        auto v142 = (v28 + v52);
                        auto v141 = (v142 * d.vs);
                        auto v138 = (v139 + v141);
                        auto v137 = (v138 + v25);
                        *(threadgroup half4*)(cache+v133)=*(device const half4*)(v+v137);
                    } else {
                        *(threadgroup half4*)(cache+v133)=half4(0);
                    }
                    v25 = (v25 + 4u);
                } else {
                    break;
                }
            }
        }
        auto v146 = v54;
        auto v147 = simd_shuffle_xor(v54,ushort(1u));
        auto v145 = max(v146,v147);
        v54 = v145;
        auto v149 = v54;
        auto v150 = simd_shuffle_xor(v54,ushort(8u));
        auto v148 = max(v149,v150);
        v54 = v148;
        auto v151 = (v26 - v54);
        auto v55 = fast::exp2(v151);
        auto v56 = as_type<float>(0u);
        v53 = 0u;
        while (true) {
            auto v153 = v53;
            auto v154 = (uint(BLOCK) / 8u);
            auto v152 = (v153 < v154);
            if (v152) {
                auto v160 = score[v53][0u];
                auto v159 = (v160 - v54);
                auto v155 = fast::exp2(v159);
                auto v162 = score[v53][1u];
                auto v161 = (v162 - v54);
                auto v156 = fast::exp2(v161);
                score[v53][0u]=v155;
                score[v53][1u]=v156;
                auto v157 = (v155 + v156);
                auto v165 = simd_shuffle_xor(v157,ushort(1u));
                auto v158 = (v157 + v165);
                auto v166 = v56;
                auto v168 = simd_shuffle_xor(v158,ushort(8u));
                auto v167 = (v158 + v168);
                v56 = (v166 + v167);
                v53 = (v53 + 1u);
            } else {
                break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v170 = metal::fma(v27, v55, v56);
        v27 = v170;
        auto v171 = v54;
        v26 = v171;
        v25 = 0u;
        #pragma clang loop unroll(full)
        for (; v25 < 16u; v25 += 1u) {
            reinterpret_cast<thread float2&>(acc.thread_elements())=result[v25]*v55;
            v53 = 0u;
            while (true) {
                auto v175 = v53;
                auto v176 = (uint(BLOCK) / 8u);
                auto v174 = (v175 < v176);
                if (v174) {
                    reinterpret_cast<thread float2&>(a.thread_elements())=score[v53];
                    auto v182 = (v53 * 8u);
                    auto v181 = (v182 + v17);
                    auto v180 = (v181 * 264u);
                    auto v183 = (v25 * 8u);
                    auto v179 = (v180 + v183);
                    auto v178 = (v179 + v23);
                    reinterpret_cast<thread half2&>(b.thread_elements())=*(threadgroup half2*)(cache+v178);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(acc,a,b,acc);
                    v53 = (v53 + 1u);
                } else {
                    break;
                }
            }
            result[v25]=reinterpret_cast<thread float2&>(acc.thread_elements());
        }
        v28 = (v28 + uint(BLOCK));
    }
    auto v188 = (v17 >= d.n);
    if (v188) {
        return;
    }
    auto v191 = (v19 * d.n);
    auto v190 = (v191 + v17);
    auto v189 = (v190 * d.parts);
    auto v30 = (v189 + tile.x);
    auto v192 = (v20 > v21);
    if (v192) {
        v27 = as_type<float>(0u);
    }
    auto v194 = (v18 + v14);
    auto v193 = (v194 == 0u);
    if (v193) {
        auto v196 = v26;
        auto v197 = M_LN2_F;
        auto v195 = (v196 * v197);
        stats[v30]=float2(v195,v27);
    }
    v25 = 0u;
    #pragma clang loop unroll(full)
    for (; v25 < 16u; v25 += 1u) {
        auto v202 = (v30 * 256u);
        auto v201 = (v202 + v23);
        auto v203 = (v25 * 8u);
        auto v200 = (v201 + v203);
        auto v204 = (v20 > v21);
        if (v204) {
            *(device float2*)(partials+v200)=float2(0);
        } else {
            *(device float2*)(partials+v200)=result[v25];
        }
    }

        }
        kernel void merge_qkv(device const float* partials,device const float2* stats,
            constant Dims& d,device half* out,uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]){

float4 vectors[2]={float4(0),float4(0)};
    auto v3 = (row * d.parts);
    auto v4 = (v3 + d.parts);
    auto v5 = -FLT_MAX;
    auto v6 = (v3 + lane);
    for (; v6 < v4; v6 += 32u) {
        auto v12 = v5;
        auto v13 = stats[v6].x;
        auto v11 = max(v12,v13);
        v5 = v11;
    }
    auto v14 = simd_max(v5);
    v5 = v14;
    auto v7 = as_type<float>(0u);
    v6 = (v3 + lane);
    for (; v6 < v4; v6 += 32u) {
        auto v19 = stats[v6].x;
        auto v18 = (v19 - v5);
        auto v17 = metal::fast::exp(v18);
        auto v20 = stats[v6].y;
        auto v16 = metal::fma(v17, v20, v7);
        v7 = v16;
    }
    auto v21 = simd_sum(v7);
    auto v8 = (as_type<float>(1065353216u) / v21);
    v6 = v3;
    for (; v6 < v4; v6 += 1u) {
        auto v25 = (v6 * 256u);
        auto v26 = (lane * 8u);
        auto v23 = (v25 + v26);
        auto v28 = stats[v6].x;
        auto v27 = (v28 - v5);
        auto v24 = metal::fast::exp(v27);
        auto v30 = *(device const float4*)(partials+v23);
        auto v31 = vectors[0u];
        auto v29 = metal::fma(v24, v30, v31);
        vectors[0u]=v29;
        auto v35 = (v23 + 4u);
        auto v34 = *(device const float4*)(partials+v35);
        auto v36 = vectors[1u];
        auto v33 = metal::fma(v24, v34, v36);
        vectors[1u]=v33;
    }
    auto v38 = (row * 256u);
    auto v39 = (lane * 8u);
    auto v9 = (v38 + v39);
    auto v41 = vectors[0u];
    auto v40 = (v41 * v8);
    *(device half4*)(out+v9)=half4(v40);
    auto v43 = (v9 + 4u);
    auto v45 = vectors[1u];
    auto v44 = (v45 * v8);
    *(device half4*)(out+v43)=half4(v44);

        }
)msl";
}
inline std::string striped(unsigned group, unsigned bits, const std::string& matrix){
    return R"msl(#define GROUP )msl" + std::to_string(group) + R"msl(
#define BITS )msl" + std::to_string(bits) + R"msl(
)msl" + matrix + R"msl(
)msl";
}
inline constexpr char swiglu_store[] = R"msl(// swiglu(gate, up) of the compiled mlx-vlm activation: both rounded to T,
// silu(gate) = gate * sigmoid(gate), then times up, each op in T.
template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {


    auto v2 = (simd_lid == 0u);
    if (v2) {
        auto v3 = 0u;
        #pragma clang loop unroll(full)
        for (; v3 < uint(RPS); v3 += 1u) {
            auto v7 = result[v3];
            auto v5 = float(half(v7));
            auto v9 = (v3 + uint(RPS));
            auto v8 = result[v9];
            auto v6 = float(half(v8));
            auto v10 = v3;
            auto v14 = float(gabbro_mlx_sigmoid(half(v5)));
            auto v13 = (v5 * v14);
            auto v12 = float(half(v13));
            auto v11 = (v12 * v6);
            yp[v10]=T(v11);
        }
    }

}
)msl";
inline std::string tiled(unsigned activate, const std::string& activation, unsigned experts, unsigned gate, const std::string& sigmoid, unsigned group, unsigned bits, unsigned tile, unsigned split, const std::string& matrix){
    return R"msl(#if )msl" + std::to_string(activate) + R"msl(
#define HC_ACTIVATE
)msl" + activation + R"msl(
#endif
#if )msl" + std::to_string(experts) + R"msl(
#define EXPERTS
#if )msl" + std::to_string(gate) + R"msl(
#include <metal_stdlib>
#define EXPERT_GATE
)msl" + sigmoid + R"msl(
#endif
#endif
#define GROUP )msl" + std::to_string(group) + R"msl(
#define BITS )msl" + std::to_string(bits) + R"msl(
#define GEMM_TILE )msl" + std::to_string(tile) + R"msl(
#define SPLIT )msl" + std::to_string(split) + R"msl(
)msl" + matrix + R"msl(
)msl";
}
namespace entry {
inline constexpr char affine_rows[] = "affine_rows";
inline constexpr char append_index[] = "append_index";
inline constexpr char attention_rms[] = "attention_rms";
inline constexpr char combine_routes[] = "combine_routes";
inline constexpr char dense_tile[] = "dense_tile";
inline constexpr char dense_vector[] = "dense_vector";
inline constexpr char expert_down[] = "expert_down";
inline constexpr char expert_gate[] = "expert_gate";
inline constexpr char expert_rows[] = "expert_rows";
inline constexpr char gdn_inputs8[] = "gdn_inputs8";
inline constexpr char gqa_blocks[] = "gqa_blocks";
inline constexpr char gqa_finish[] = "gqa_finish";
inline constexpr char hc_down[] = "hc_down";
inline constexpr char hc_down_single[] = "hc_down_single";
inline constexpr char hc_up[] = "hc_up";
inline constexpr char long_prob[] = "long_prob";
inline constexpr char lora_column[] = "lora_column";
inline constexpr char lora_down[] = "lora_down";
inline constexpr char lora_expand[] = "lora_expand";
inline constexpr char lora_scalar[] = "lora_scalar";
inline constexpr char lora_up[] = "lora_up";
inline constexpr char lora_vector[] = "lora_vector";
inline constexpr char masked_qk[] = "masked_qk";
inline constexpr char materialize[] = "materialize";
inline constexpr char merge_qkv[] = "merge_qkv";
inline constexpr char mtp_pack_scaled[] = "mtp_pack_scaled";
inline constexpr char mtp_unpack_scaled[] = "mtp_unpack_scaled";
inline constexpr char packed_swiglu[] = "packed_swiglu";
inline constexpr char prompt_prob[] = "prompt_prob";
inline constexpr char prompt_pv[] = "prompt_pv";
inline constexpr char prompt_qk[] = "prompt_qk";
inline constexpr char prompt_sum[] = "prompt_sum";
inline constexpr char qwen35_ane_pack_input_tiled_float16_t[] = "qwen35_ane_pack_input_tiled_float16_t";
inline constexpr char recover_state[] = "recover_state";
inline constexpr char shared_swiglu[] = "shared_swiglu";
inline constexpr char split_qkv[] = "split_qkv";
inline constexpr char token_streams[] = "token_streams";
}
}
