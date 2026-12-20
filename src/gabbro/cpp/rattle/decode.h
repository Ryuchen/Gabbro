#pragma once
namespace rattle {
// Generated from affine_dot.rt, SHA-256 909e2571fe2ced2c1f2b81dd9d9a631edd99a53ae39e787f712ab5786d647c85
inline constexpr char affine_dot[] = R"msl(

    auto v2 = as_type<float>(0u);
    auto v5 = (1u << uint(bits));
    auto v3 = (v5 - 1u);
    auto v4 = 0u;
    while (v4 < uint(N)) {
        auto v7 = (uint(bits) == 8u);
        if (v7) {
            auto v8 = v2;
            auto v10 = xt[v4];
            auto v12 = uint(w[v4]);
            auto v11 = float(v12);
            auto v9 = (v10 * v11);
            v2 = (v8 + v9);
            v4 = (v4 + 1u);
        } else {
            auto v13 = (uint(bits) == 6u);
            if (v13) {
                auto v20 = (v4 / 4u);
                auto v14 = (v20 * 3u);
                auto v15 = uint(w[v14]);
                auto v21 = (v14 + 1u);
                auto v16 = uint(w[v21]);
                auto v22 = (v14 + 2u);
                auto v17 = uint(w[v22]);
                auto v23 = (v4 + 1u);
                auto v18 = xt[v23];
                auto v24 = (v4 + 2u);
                auto v19 = xt[v24];
                auto v25 = v2;
                auto v27 = xt[v4];
                auto v29 = (v15 & 63u);
                auto v28 = float(v29);
                auto v26 = (v27 * v28);
                v2 = (v25 + v26);
                auto v30 = v2;
                auto v33 = (v15 & 192u);
                auto v32 = float(v33);
                auto v31 = (v18 * v32);
                v2 = (v30 + v31);
                auto v34 = v2;
                auto v36 = (v18 * as_type<float>(1132462080u));
                auto v38 = (v16 & 15u);
                auto v37 = float(v38);
                auto v35 = (v36 * v37);
                v2 = (v34 + v35);
                auto v39 = v2;
                auto v42 = (v16 & 240u);
                auto v41 = float(v42);
                auto v40 = (v19 * v41);
                v2 = (v39 + v40);
                auto v43 = v2;
                auto v45 = (v19 * as_type<float>(1132462080u));
                auto v47 = (v17 & 3u);
                auto v46 = float(v47);
                auto v44 = (v45 * v46);
                v2 = (v43 + v44);
                auto v48 = v2;
                auto v51 = (v4 + 3u);
                auto v50 = xt[v51];
                auto v53 = (v17 & 252u);
                auto v52 = float(v53);
                auto v49 = (v50 * v52);
                v2 = (v48 + v49);
                v4 = (v4 + 4u);
            } else {
                auto v54 = (uint(bits) == 4u);
                if (v54) {
                    auto v60 = (v4 / 4u);
                    auto v55 = uint(((device const ushort*)w)[v60]);
                    auto v61 = xt[v4];
                    auto v63 = (v55 & 15u);
                    auto v62 = float(v63);
                    auto v56 = (v61 * v62);
                    auto v65 = (v4 + 1u);
                    auto v64 = xt[v65];
                    auto v67 = (v55 & 240u);
                    auto v66 = float(v67);
                    auto v57 = (v64 * v66);
                    auto v69 = (v4 + 2u);
                    auto v68 = xt[v69];
                    auto v71 = (v55 & 3840u);
                    auto v70 = float(v71);
                    auto v58 = (v68 * v70);
                    auto v73 = (v4 + 3u);
                    auto v72 = xt[v73];
                    auto v75 = (v55 & 61440u);
                    auto v74 = float(v75);
                    auto v59 = (v72 * v74);
                    auto v76 = v2;
                    auto v79 = (v56 + v57);
                    auto v78 = (v79 + v58);
                    auto v77 = (v78 + v59);
                    v2 = (v76 + v77);
                    v4 = (v4 + 4u);
                } else {
                    auto v80 = (uint(bits) == 2u);
                    if (v80) {
                        auto v86 = (v4 / 4u);
                        auto v81 = uint(w[v86]);
                        auto v87 = xt[v4];
                        auto v89 = (v81 & 3u);
                        auto v88 = float(v89);
                        auto v82 = (v87 * v88);
                        auto v91 = (v4 + 1u);
                        auto v90 = xt[v91];
                        auto v93 = (v81 & 12u);
                        auto v92 = float(v93);
                        auto v83 = (v90 * v92);
                        auto v95 = (v4 + 2u);
                        auto v94 = xt[v95];
                        auto v97 = (v81 & 48u);
                        auto v96 = float(v97);
                        auto v84 = (v94 * v96);
                        auto v99 = (v4 + 3u);
                        auto v98 = xt[v99];
                        auto v101 = (v81 & 192u);
                        auto v100 = float(v101);
                        auto v85 = (v98 * v100);
                        auto v102 = v2;
                        auto v105 = (v82 + v83);
                        auto v104 = (v105 + v84);
                        auto v103 = (v104 + v85);
                        v2 = (v102 + v103);
                        v4 = (v4 + 4u);
                    } else {
                        auto v109 = (v4 * uint(bits));
                        auto v106 = (v109 / 8u);
                        auto v110 = (v4 * uint(bits));
                        auto v107 = (v110 % 8u);
                        auto v108 = xt[v4];
                        auto v111 = v2;
                        auto v115 = uint(w[v106]);
                        auto v116 = (v3 << v107);
                        auto v114 = (v115 & v116);
                        auto v113 = float(v114);
                        auto v112 = (v108 * v113);
                        v2 = (v111 + v112);
                        auto v118 = (v107 + uint(bits));
                        auto v117 = (v118 > 8u);
                        if (v117) {
                            auto v121 = (v106 + 1u);
                            auto v120 = uint(w[v121]);
                            auto v123 = (8u - v107);
                            auto v122 = (v3 >> v123);
                            auto v119 = (v120 & v122);
                            auto v124 = v2;
                            auto v126 = (v108 * as_type<float>(1132462080u));
                            auto v127 = float(v119);
                            auto v125 = (v126 * v127);
                            v2 = (v124 + v125);
                        }
                        v4 = (v4 + 1u);
                    }
                }
            }
        }
    }
    return scale*v2+sum*bias;
)msl";
// Generated from affine_load.rt, SHA-256 98878847ee90340b459db4d420cb54f4765dc5bb7fd9387859d4a1758d8c7d6e
inline constexpr char affine_load[] = R"msl(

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
)msl";
// Generated from affine_projection.rt, SHA-256 749824eb3634eb3a5f48386c0b0aa9fc0578d19242e818742655bbc74e8fc257
inline constexpr char affine_projection[] = R"msl(
float acc[TILE][columns]={}, v[TILE][width], sum[TILE];
#ifdef DRAFT_ROWS
#define select_row(row) ((row)>=uint(selection[0])?uint(selection[2+(row)-selection[0]]):(row))
#else
#define select_row(row) (row)
#endif
    auto v15 = (group.x * 2u);
    auto v14 = (v15 + simd);
    auto v11 = (v14 * uint(columns));
    auto v16 = (v11 >= uint(OUTPUTS));
    if (v16) {
        return;
    }
    auto v12 = (lane * width);
    while (v12 < uint(INPUTS)) {
        auto v18 = 0u;
        #pragma clang loop unroll(full)
        for (; v18 < uint(TILE); v18 += 1u) {
            auto v21 = v18;
            auto v25 = (group.y * uint(TILE));
            auto v24 = (v25 + v18);
            auto v23 = (v24 * uint(INPUTS));
            auto v22 = (v23 + v12);
            sum[v21]=hc_load_vector<half,width,BITS>(x+v22,v[v21]);
        }
        auto v19 = 0u;
        #pragma clang loop unroll(full)
        for (; v19 < uint(columns); v19 += 1u) {
            auto v28 = (v11 + v19);
            auto v31 = (v28 >= uint(OUTPUTS));
            if (v31) {
                v28 = (uint(OUTPUTS) - 1u);
            }
            auto v32 = select_row(v28);
            v28 = v32;
            auto v34 = v28;
            auto v35 = (uint(INPUTS) / uint(GS));
            auto v33 = (v34 * v35);
            auto v36 = (v12 / uint(GS));
            auto v29 = (v33 + v36);
            auto v38 = v28;
            auto v40 = (uint(INPUTS) * uint(BITS));
            auto v39 = (v40 / 8u);
            auto v37 = (v38 * v39);
            auto v42 = (v12 * uint(BITS));
            auto v41 = (v42 / 8u);
            auto v30 = (v37 + v41);
            v18 = 0u;
            #pragma clang loop unroll(full)
            for (; v18 < uint(TILE); v18 += 1u) {
                acc[v18][v19]+=hc_qdot<width,BITS>(weights+v30,v[v18],scales[v29],biases[v29],sum[v18]);
            }
        }
        auto v45 = v12;
        auto v46 = (32u * width);
        v12 = (v45 + v46);
    }
    auto v13 = 0u;
    #pragma clang loop unroll(full)
    for (; v13 < uint(TILE); v13 += 1u) {
        auto v48 = 0u;
        #pragma clang loop unroll(full)
        for (; v48 < uint(columns); v48 += 1u) {
            auto v51 = acc[v13][v48];
            auto v50 = simd_sum(v51);
            auto v52 = (lane == 0u);
            if (v52) {
                auto v54 = (v11 + v48);
                auto v53 = (v54 < uint(OUTPUTS));
                if (v53) {
                    auto v59 = (group.y * uint(TILE));
                    auto v58 = (v59 + v13);
                    auto v57 = (v58 * uint(OUTPUTS));
                    auto v56 = (v57 + v11);
                    auto v55 = (v56 + v48);
                    store_projection(v55, v50);
                }
            }
        }
    }
)msl";
// Generated from append_index.rt, SHA-256 0dfb8f92eddddd32f93f6a57c389a6cb7c9c03bbf7f62778af7307cf6bb4dfa6
inline constexpr char append_index[] = R"msl(
threadgroup half pooled[128]; half values[4];
    auto v8 = (start / 4u);
    auto v9 = (start + count);
    auto v10 = group;
    auto v12 = (reuse != 0u);
    if (v12) {
        v10 = (v10 + v8);
    }
    auto v14 = (8u + v10);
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
                    auto v33 = (v22 % 8u);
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
        for (; v89 < 8u; v89 += 1u) {
            auto v94 = (v9 - 1u);
            auto v97 = (v9 - 1u);
            auto v96 = (v97 - v89);
            auto v95 = (v96 % 8u);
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
)msl";
// Generated from attention_rms.rt, SHA-256 f9b4bac68d571ed4a726c92ff9f07b287289621bd15139e545f159cd6a14158d
inline constexpr char attention_rms[] = R"msl(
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
)msl";
// Generated from block_scores.rt, SHA-256 c57c1743abb7c4942c20f1d1fd527db62a544c7080d9db8d9947e722df1ff8e6
inline constexpr char block_scores[] = R"msl(
simdgroup_float8x8 a,b,acc;
    threadgroup float dot[128];
    float sum[2]={};
    auto v13 = (lane & 16u);
    auto v12 = (v13 / 4u);
    auto v15 = (lane / 2u);
    auto v14 = (v15 & 3u);
    auto v6 = (v12 + v14);
    auto v17 = (lane / 2u);
    auto v16 = (v17 & 4u);
    auto v19 = (lane & 1u);
    auto v18 = (2u * v19);
    auto v7 = (v16 + v18);
    auto v20 = (group.y * 8u);
    auto v8 = (v20 + v6);
    auto v21 = (group.x * 8u);
    auto v9 = (v21 + v7);
    auto v10 = 0u;
    auto v11 = 8u;
    auto v22 = (prompt != 0u);
    if (v22) {
        v11 = uint(rows);
    }
    while (true) {
        auto v24 = v10;
        auto v25 = (4u * uint(rows));
        auto v23 = (v24 < v25);
        if (v23) {
            auto v26 = (v10 + v8);
            auto v28 = (prompt != 0u);
            if (v28) {
                auto v29 = (v8 >= uint(rows));
                if (v29) {
                    v26 = (4u * uint(rows));
                }
            }
            acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
            auto v27 = 0u;
            #pragma clang loop unroll(full)
            for (; v27 < 128u; v27 += 8u) {
                auto v32 = 0u;
                #pragma clang loop unroll(full)
                for (; v32 < 2u; v32 += 1u) {
                    auto v34 = v32;
                    auto v35 = v26;
                    auto v37 = (v27 + v7);
                    auto v36 = (v37 + v32);
                    a.thread_elements()[v34]=v35<uint(rows)*4?float(q[v35*128+v36]):0.f;
                    auto v39 = v32;
                    auto v40 = (v9 + v32);
                    auto v41 = (v27 + v6);
                    b.thread_elements()[v39]=v40<uint(blocks)?float(keys[v40*128+v41]):0.f;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
            auto v44 = (prompt != 0u);
            if (v44) {
                sum[0u]+=max(0.f,acc.thread_elements()[0u]);
                sum[1u]+=max(0.f,acc.thread_elements()[1u]);
            } else {
                auto v47 = (v10 * 8u);
                simdgroup_store(acc,dot+v47,8);
            }
            v10 = (v10 + v11);
        } else {
            break;
        }
    }
    auto v49 = (prompt != 0u);
    if (v49) {
        auto v50 = (v8 < uint(rows));
        if (v50) {
            auto v51 = 0u;
            #pragma clang loop unroll(full)
            for (; v51 < 2u; v51 += 1u) {
                auto v54 = (v9 + v51);
                auto v53 = (v54 < uint(blocks));
                if (v53) {
                    auto v57 = (v8 * uint(blocks));
                    auto v56 = (v57 + v9);
                    auto v55 = (v56 + v51);
                    auto v58 = float(sum[v51]);
                    scores[v55]=v58/sqrt(128.f);
                }
            }
        }
    } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto v60 = (lane / 8u);
        auto v63 = (group.x * 8u);
        auto v64 = (lane % 8u);
        auto v61 = (v63 + v64);
        auto v65 = (v60 < uint(rows));
        if (v65) {
            auto v66 = (v61 < uint(blocks));
            if (v66) {
                auto v67 = as_type<float>(0u);
                auto v68 = 0u;
                #pragma clang loop unroll(full)
                for (; v68 < 4u; v68 += 1u) {
                    auto v70 = v67;
                    auto v76 = (v68 * uint(rows));
                    auto v75 = (v76 + v60);
                    auto v74 = (v75 * 8u);
                    auto v77 = (lane % 8u);
                    auto v73 = (v74 + v77);
                    auto v72 = float(dot[v73]);
                    auto v71 = max(v72, 0.f);
                    v67 = (v70 + v71);
                }
                auto v79 = (v60 * uint(blocks));
                auto v78 = (v79 + v61);
                scores[v78]=v67/sqrt(128.f);
            }
        }
    }
)msl";
// Generated from causal_mask.rt, SHA-256 8815e610dd9d8a9da85fffcdf04eb4182b9876e33dd013a7816ec1328d55bd11
inline constexpr char causal_mask[] = R"msl(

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
)msl";
// Generated from column_dot.rt, SHA-256 18510c7aa4180006d4edc7db0add15f89f9605514c4c12a41cc40c9e4b289078
inline constexpr char column_dot[] = R"msl(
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
)msl";
// Generated from combine_routes.rt, SHA-256 ad74a9818070431f6d07fb0d4f1f85c1ed53f59464f79a1d329511fa243ba519
inline constexpr char combine_routes[] = R"msl(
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
)msl";
// Generated from dense_streams.rt, SHA-256 dbb5e694934a289feea58d0868316e96626f8bacba7ce2b64c3659b0dcaf03c3
inline constexpr char dense_streams[] = R"msl(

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
)msl";
// Generated from dense_tile.rt, SHA-256 6ae4226f2c5536a6a001dad675e5fb55e607492169a741033c775baa447c919d
inline constexpr char dense_tile[] = R"msl(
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
                auto v45 = v36;
                auto v47 = (v35 + v8);
                auto v46 = (v47 + v36);
                left.thread_elements()[v45]=(v9<d.x && v46<d.z)?float(x[v9*d.z+v46]):0.f;
                auto v49 = v36;
                auto v50 = (v10 + v36);
                auto v51 = (v35 + v7);
                right.thread_elements()[v49]=(v50<d.y && v51<d.z)?float(w[v50*d.z+v51]):0.f;
            }
            simdgroup_multiply_accumulate(acc,left,right,acc);
        }
        total+=reinterpret_cast<thread float2&>(acc.thread_elements());
    }
    auto v55 = (v9 < d.x);
    if (v55) {
        auto v56 = 0u;
        #pragma clang loop unroll(full)
        for (; v56 < 2u; v56 += 1u) {
            auto v59 = (v10 + v56);
            auto v58 = (v59 < d.y);
            if (v58) {
                auto v62 = (v9 * d.y);
                auto v61 = (v62 + v10);
                auto v60 = (v61 + v56);
                out[v60]=Result(total[v56]);
            }
        }
    }
)msl";
// Generated from dense_vector.rt, SHA-256 5deb7fa1d5f8386260b75fac55c0dcd809a386a7bd8055091200563a2bd92a88
inline constexpr char dense_vector[] = R"msl(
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
)msl";
// Generated from draft_add.rt, SHA-256 05eb6a612a07dea1be6285c2e9b621dd212e61a56adedd2a3e093d6733eba327
inline constexpr char draft_add[] = R"msl(

    auto v2 = float(projected[i]);
    auto v6 = (i / 8192u);
    auto v5 = (v6 * 2048u);
    auto v7 = (i % 2048u);
    auto v4 = (v5 + v7);
    auto v3 = float(embedding[v4]);
    auto v1 = (v2 + v3);
    h[i]=half(v1);
)msl";
// Generated from expand_ple.rt, SHA-256 f6f89c45a92bb5889d5b1b9b31b96b5d794ba88695edad676d77d8a7e1c1130c
inline constexpr char expand_ple[] = R"msl(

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
)msl";
// Generated from expert_dot.rt, SHA-256 4d549b2abed158f8a53329c3b7aaabbbab211a6245d37012607015fb870c51ae
inline constexpr char expert_dot[] = R"msl(

    auto v1 = (uint(bits) == 3u);
    if (v1) {
        dot+=half(ushort(words[0u] & 7u))*coeff[0u];
        dot+=half(ushort(words[0u] & 56u))*coeff[1u];
        dot+=half(ushort(words[0u] & 192u))*coeff[2u];
        dot+=half(ushort(words[0u] & 256u))*coeff[3u];
        dot+=half(ushort(words[0u] & 3584u))*coeff[4u];
        dot+=half(ushort(words[0u] & 28672u))*coeff[5u];
        dot+=half(ushort(words[0u] & 32768u))*coeff[6u];
        dot+=half(ushort(words[1u] & 3u))*coeff[7u];
        dot+=half(ushort(words[1u] & 28u))*coeff[8u];
        dot+=half(ushort(words[1u] & 224u))*coeff[9u];
        dot+=half(ushort(words[1u] & 1792u))*coeff[10u];
        dot+=half(ushort(words[1u] & 14336u))*coeff[11u];
        dot+=half(ushort(words[1u] & 49152u))*coeff[12u];
        dot+=half(ushort(words[2u] & 1u))*coeff[13u];
        dot+=half(ushort(words[2u] & 14u))*coeff[14u];
        dot+=half(ushort(words[2u] & 112u))*coeff[15u];
        dot+=half(ushort(words[2u] & 128u))*coeff[16u];
        dot+=half(ushort(words[2u] & 768u))*coeff[17u];
        dot+=half(ushort(words[2u] & 7168u))*coeff[18u];
        dot+=half(ushort(words[2u] & 57344u))*coeff[19u];
    } else {
        auto v22 = (uint(bits) == 4u);
        if (v22) {
            auto v23 = 0u;
            #pragma clang loop unroll(full)
            for (; v23 < 4u; v23 += 1u) {
                dot+=a[4*v23]*float(words[v23]&15u)+a[4*v23+1]*float(words[v23]&240u)+a[4*v23+2]*float(words[v23]&3840u)+a[4*v23+3]*float(words[v23]&61440u);
            }
        } else {
            auto v26 = 0u;
            #pragma clang loop unroll(full)
            for (; v26 < 8u; v26 += 1u) {
                dot+=a[v26]*p[v26];
            }
        }
    }
)msl";
// Generated from expert_down.rt, SHA-256 39075272cfd610e67b1731888c86a479f8ad0b8734b597f9995f05e3a1f83835
inline constexpr char expert_down[] = R"msl(
threadgroup T part[NPART * RPS];
float result[RPS];
    auto v6 = (threadgroup_position_in_grid.y % uint(M));
    auto v9 = (threadgroup_position_in_grid.y / uint(M));
    auto v7 = (v9 * uint(RPS));
    auto v8 = (v6 * 4609u);
    auto v10 = (simdgroup_index_in_threadgroup == 8u);
    if (v10) {
        auto v11 = (v8 + 4096u);
        project<8,128,T,KS,RPS,0>((device const uchar*)sd_w,sd_s,sd_b,v7,(device const uchar*)sd_w,sd_s,sd_b,v7,x+v11,thread_index_in_simdgroup,result);
    } else {
        auto v15 = (v6 * 8u);
        auto v14 = (v15 + simdgroup_index_in_threadgroup);
        auto v13 = rhs[v14];
        auto v17 = (v13 * 2048u);
        auto v16 = (v17 + v7);
        auto v19 = (simdgroup_index_in_threadgroup * 512u);
        auto v18 = (v8 + v19);
        project<BITS,64,T,K,RPS,0>((device const uchar*)w,scales,biases,v16,(device const uchar*)w,scales,biases,v16,x+v18,thread_index_in_simdgroup,result);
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
)msl";
// Generated from expert_gate.rt, SHA-256 74783c12b2b8e924c482782880caddb3d11da4404ccb7d42f8fbcc66557dabfc
inline constexpr char expert_gate[] = R"msl(
float gate[M]={},up[M]={},g[8],u[8];
float result[2 * RPS];
float2 pair[2];
    auto v4 = threadgroup_position_in_grid.y;
    auto v13 = (uint(M) > 1u);
    if (v13) {
        auto v14 = (threadgroup_position_in_grid.y >= uint(M));
        if (v14) {
            auto v16 = (uint(M) + 256u);
            auto v15 = (threadgroup_position_in_grid.y < v16);
            if (v15) {
                auto v21 = (threadgroup_position_in_grid.y - uint(M));
                auto v20 = (v21 * 2u);
                auto v17 = (v20 + simdgroup_index_in_threadgroup);
                auto v18 = (thread_index_in_simdgroup * 8u);
                for (; v18 < 2048u; v18 += 256u) {
                    auto v26 = (v17 * 16u);
                    auto v27 = (v18 / 128u);
                    auto v23 = (v26 + v27);
                    auto v24 = 0u;
                    #pragma clang loop unroll(full)
                    for (; v24 < 8u; v24 += 1u) {
                        auto v29 = v24;
                        auto v32 = (v17 * 2048u);
                        auto v31 = (v32 + v18);
                        auto v30 = (v31 + v24);
                        g[v29]=((device const uchar*)sg_w)[v30],u[v29]=((device const uchar*)su_w)[v30];
                    }
                    auto v25 = 0u;
                    #pragma clang loop unroll(full)
                    for (; v25 < uint(M); v25 += 1u) {
                        auto v35 = as_type<float>(0u);
                        auto v36 = as_type<float>(0u);
                        auto v37 = as_type<float>(0u);
                        v24 = 0u;
                        #pragma clang loop unroll(full)
                        for (; v24 < 8u; v24 += 1u) {
                            auto v42 = (v25 * 2048u);
                            auto v41 = (v42 + v18);
                            auto v40 = (v41 + v24);
                            auto v39 = float(x[v40]);
                            v35 = (v35 + v39);
                            auto v44 = g[v24];
                            auto v43 = metal::fma(v39, v44, v36);
                            v36 = v43;
                            auto v46 = u[v24];
                            auto v45 = metal::fma(v39, v46, v37);
                            v37 = v45;
                        }
                        gate[v25]+=float(sg_s[v23])*v36+v35*float(sg_b[v23]);
                        up[v25]+=float(su_s[v23])*v37+v35*float(su_b[v23]);
                    }
                }
                auto v19 = 0u;
                #pragma clang loop unroll(full)
                for (; v19 < uint(M); v19 += 1u) {
                    auto v51 = gate[v19];
                    auto v50 = simd_sum(v51);
                    result[0u]=v50;
                    auto v54 = up[v19];
                    auto v53 = simd_sum(v54);
                    result[1u]=v53;
                    auto v58 = (v19 * 4609u);
                    auto v57 = (v58 + 4096u);
                    auto v56 = (v57 + v17);
                    swiglu_store<T,1>(result,y+v56,thread_index_in_simdgroup);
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
    auto v60 = (v8 == 0u);
    if (v60) {
        auto v61 = (simdgroup_index_in_threadgroup == 0u);
        if (v61) {
            project<8,64,T,K,1,0>((device const uchar*)g_w,g_s,g_b,0,(device const uchar*)g_w,g_s,g_b,0,x+v6,thread_index_in_simdgroup,result);
            auto v63 = (thread_index_in_simdgroup == 0u);
            if (v63) {
                auto v64 = (v7 + 4608u);
                auto v65 = result[0u];
                y[v64] = half(v65);
            }
        }
        return;
    }
    auto v67 = (uint(M) > 1u);
    if (v67) {
        v8 = (v8 + 128u);
    }
    auto v68 = (v8 <= 128u);
    if (v68) {
        auto v71 = (v8 - 1u);
        auto v70 = (v71 * 4u);
        auto v72 = (simdgroup_index_in_threadgroup * 2u);
        auto v69 = (v70 + v72);
        project<8,128,T,K,RPS,RPS>((device const uchar*)sg_w,sg_s,sg_b,v69,(device const uchar*)su_w,su_s,su_b,v69,x+v6,thread_index_in_simdgroup,result);
        auto v75 = (v7 + 4096u);
        auto v74 = (v75 + v69);
        swiglu_store<T,RPS>(result,y+v74,thread_index_in_simdgroup);
        return;
    }
    v8 = (v8 - 129u);
    auto v9 = (v8 / 128u);
    auto v78 = (v8 % 128u);
    auto v77 = (v78 * 4u);
    auto v79 = (simdgroup_index_in_threadgroup * 2u);
    auto v10 = (v77 + v79);
    auto v80 = (v5 * 8u);
    auto v11 = (v80 + v9);
    auto v12 = rhs[v11];
    auto v81 = (uint(M) > 1u);
    if (v81) {
        auto v82 = 0u;
        auto v88 = (uint(M) * 8u);
        auto v87 = (thread_index_in_simdgroup < v88);
        if (v87) {
            auto v90 = rhs[thread_index_in_simdgroup];
            auto v89 = (v90 == v12);
            if (v89) {
                v82 = (1u << thread_index_in_simdgroup);
            }
        }
        auto v83 = simd_sum(v82);
        auto v92 = (1u << v11);
        auto v91 = (v92 - 1u);
        auto v84 = (v83 & v91);
        auto v93 = popcount(v84);
        auto v85 = (v93 & 1u);
        auto v94 = (v83 - v84);
        auto v95 = (1u << v11);
        auto v86 = (v94 - v95);
        auto v97 = (v85 | v86);
        auto v96 = (v97 > 0u);
        if (v96) {
            auto v98 = 0u;
            auto v100 = (v85 > 0u);
            if (v100) {
                auto v101 = clz(v84);
                v98 = (31u - v101);
            } else {
                auto v102 = ctz(v86);
                v98 = v102;
            }
            auto v99 = (v10 + v85);
            auto v104 = (v12 * 1024u);
            auto v103 = (v104 + v99);
            auto v106 = (v98 / 8u);
            auto v105 = (v106 * 2048u);
            project<BITS,64,T,K,1,1>((device const uchar*)w,scales,biases,v103,(device const uchar*)w,scales,biases,v103+NI,x+v6,thread_index_in_simdgroup,pair,x+v105);
            result[0]=pair[0][0u],result[1]=pair[1][0u];
            auto v111 = (v9 * 512u);
            auto v110 = (v7 + v111);
            auto v109 = (v110 + v99);
            swiglu_store<T,1>(result,y+v109,thread_index_in_simdgroup);
            result[0]=pair[0][1u],result[1]=pair[1][1u];
            auto v117 = (v98 / 8u);
            auto v116 = (v117 * 4609u);
            auto v119 = (v98 % 8u);
            auto v118 = (v119 * 512u);
            auto v115 = (v116 + v118);
            auto v114 = (v115 + v99);
            swiglu_store<T,1>(result,y+v114,thread_index_in_simdgroup);
            return;
        }
    }
    auto v122 = (v12 * 1024u);
    auto v121 = (v122 + v10);
    project<BITS,64,T,K,RPS,RPS>((device const uchar*)w,scales,biases,v121,(device const uchar*)w,scales,biases,v121+NI,x+v6,thread_index_in_simdgroup,result);
    auto v126 = (v9 * 512u);
    auto v125 = (v7 + v126);
    auto v124 = (v125 + v10);
    swiglu_store<T,RPS>(result,y+v124,thread_index_in_simdgroup);
)msl";
// Generated from expert_inputs.rt, SHA-256 e96c68bdc42e077d617f1de22cfe80ea9ef4ff82b9c104d35158bb25f2353f6a
inline constexpr char expert_inputs[] = R"msl(

    auto v1 = 0u;
    auto v2 = (uint(bits) == 3u);
    if (v2) {
        for (; v1 < 16u; v1 += 8u) {
            sum+=subtotal(x,v1,8u);
            auto v4 = 0u;
            #pragma clang loop unroll(full)
            for (; v4 < 8u; v4 += 1u) {
                auto v7 = (v1 + v4);
                auto v10 = (3u * v4);
                auto v9 = (v10 % 8u);
                auto v8 = (1u << v9);
                a[v7]=x[v7]/float(v8);
            }
        }
        coeff[0u]=a[0u]*float(1u)/float(1u);
        coeff[1u]=a[1u]*float(1u)/float(1u);
        coeff[2u]=a[2u]*float(1u)/float(1u);
        coeff[3u]=a[2u]*float(1u)/float(1u);
        coeff[4u]=a[3u]*float(1u)/float(256u);
        coeff[5u]=a[4u]*float(1u)/float(256u);
        coeff[6u]=a[5u]*float(1u)/float(256u);
        coeff[7u]=a[5u]*float(256u)/float(1u);
        coeff[8u]=a[6u]*float(1u)/float(1u);
        coeff[9u]=a[7u]*float(1u)/float(1u);
        coeff[10u]=a[8u]*float(1u)/float(256u);
        coeff[11u]=a[9u]*float(1u)/float(256u);
        coeff[12u]=a[10u]*float(1u)/float(256u);
        coeff[13u]=a[10u]*float(256u)/float(1u);
        coeff[14u]=a[11u]*float(1u)/float(1u);
        coeff[15u]=a[12u]*float(1u)/float(1u);
        coeff[16u]=a[13u]*float(1u)/float(1u);
        coeff[17u]=a[13u]*float(1u)/float(1u);
        coeff[18u]=a[14u]*float(1u)/float(256u);
        coeff[19u]=a[15u]*float(1u)/float(256u);
    } else {
        auto v32 = (uint(bits) == 4u);
        if (v32) {
            for (; v1 < 16u; v1 += 4u) {
                sum+=subtotal(x,v1,4u);
                auto v34 = 0u;
                #pragma clang loop unroll(full)
                for (; v34 < 4u; v34 += 1u) {
                    auto v37 = (v1 + v34);
                    auto v39 = (4u * v34);
                    auto v38 = (1u << v39);
                    a[v37]=x[v37]/float(v38);
                }
            }
        } else {
            for (; v1 < 8u; v1 += 1u) {
                sum+=subtotal(x,v1,1u);
                a[v1]=x[v1]/float(1u);
            }
        }
    }
)msl";
// Generated from expert_rows.rt, SHA-256 3f54e6d43af9f7b6caee6cc80908bdb848629d96e684b65c6ec3bc2e5740a6bb
inline constexpr char expert_rows[] = R"msl(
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
    project<BITS,64,half,K,4,0,float>(w,scales,biases,v14,w,scales,biases,0,x+v17,lane,acc);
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
)msl";
// Generated from expert_swiglu.rt, SHA-256 19447f73237f98f5bde5de9b11a6cb0ae65c813abe1f5c4cdf4a5b87d4d59bc7
inline constexpr char expert_swiglu[] = R"msl(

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
)msl";
// Generated from fused_prompt.rt, SHA-256 99e2247b86f64c27127130289019f82d3199ca36ec1e29be36ac2b63531e4d46
inline constexpr char fused_prompt[] = R"msl(
half2 query[16];
    float2 result[16];
    threadgroup half cache[24*256];
    threadgroup float4 sums[256];
    simdgroup_float8x8 lo,hi,acc;
    simdgroup_half8x8 left,right0,right1,v0,v1;
    float4 a;
    auto v4 = (warp % 2u);
    auto v5 = (warp / 2u);
    auto v17 = (warp * 32u);
    auto v6 = (v17 + lane);
    auto v19 = (lane & 16u);
    auto v18 = (v19 / 4u);
    auto v21 = (lane / 2u);
    auto v20 = (v21 & 3u);
    auto v7 = (v18 + v20);
    auto v23 = (lane / 2u);
    auto v22 = (v23 & 4u);
    auto v25 = (lane & 1u);
    auto v24 = (2u * v25);
    auto v8 = (v22 + v24);
    auto v27 = (tile.x * 32u);
    auto v28 = (v5 * 8u);
    auto v26 = (v27 + v28);
    auto v9 = (v26 + v7);
    auto v32 = (tile.y * 2048u);
    auto v31 = (v32 + v9);
    auto v30 = (v31 * 256u);
    auto v33 = (v4 * 128u);
    auto v29 = (v30 + v33);
    auto v10 = (v29 + v8);
    auto v35 = (tile.y / 8u);
    auto v34 = (v35 * 2048u);
    auto v11 = (v34 * 256u);
    auto v36 = (tile.y / 8u);
    auto v12 = (v36 * 256u);
    auto v13 = -FLT_MAX;
    auto v14 = as_type<float>(0u);
    auto v15 = 0u;
    #pragma clang loop unroll(full)
    for (; v15 < 16u; v15 += 1u) {
        result[v15]=0.f;
        auto v39 = v15;
        auto v41 = (v15 * 8u);
        auto v40 = (v10 + v41);
        query[v39]=*(device const half2*)(q+v40);
    }
    auto v16 = 0u;
    while (true) {
        auto v44 = v16;
        auto v46 = (tile.x * 32u);
        auto v45 = (v46 + 32u);
        auto v43 = (v44 < v45);
        if (v43) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v47 = 0u;
            #pragma clang loop unroll(full)
            for (; v47 < 16u; v47 += 4u) {
                auto v60 = (v6 % 64u);
                auto v57 = (v60 * 4u);
                auto v61 = (v6 / 64u);
                auto v58 = (v61 + v47);
                auto v59 = 0u;
                #pragma clang loop unroll(full)
                for (; v59 < 4u; v59 += 1u) {
                    auto v65 = (v57 + v59);
                    auto v64 = (v65 * 24u);
                    auto v63 = (v64 + v58);
                    auto v70 = (v16 + v58);
                    auto v69 = (v70 * 256u);
                    auto v68 = (v11 + v69);
                    auto v67 = (v68 + v57);
                    auto v66 = (v67 + v59);
                    cache[v63]=k[v66];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lo=make_filled_simdgroup_matrix<float,8,8>(0.f),hi=lo;
            v15 = 0u;
            #pragma clang loop unroll(full)
            for (; v15 < 16u; v15 += 1u) {
                reinterpret_cast<thread half2&>(left.thread_elements())=query[v15];
                auto v80 = (v4 * 128u);
                auto v81 = (v15 * 8u);
                auto v79 = (v80 + v81);
                auto v78 = (v79 + v7);
                auto v77 = (v78 * 24u);
                auto v76 = (v77 + v8);
                reinterpret_cast<thread half2&>(right0.thread_elements())=*(threadgroup half2*)(cache+v76),reinterpret_cast<thread half2&>(right1.thread_elements())=*(threadgroup half2*)(cache+v76+8);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(lo,left,right0,lo),simdgroup_multiply_accumulate(hi,left,right1,hi);
            }
            sums[v6]=float4(reinterpret_cast<thread float2&>(lo.thread_elements()),reinterpret_cast<thread float2&>(hi.thread_elements()));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v89 = (v5 * 64u);
            auto v91 = (1u - v4);
            auto v90 = (v91 * 32u);
            auto v88 = (v89 + v90);
            auto v87 = (v88 + lane);
            a=(sums[v6]+sums[v87])*(M_LOG2E_F/16.f);
            auto v94 = v16;
            auto v95 = (tile.x * 32u);
            auto v93 = (v94 >= v95);
            if (v93) {
                v15 = 0u;
                #pragma clang loop unroll(full)
                for (; v15 < 4u; v15 += 1u) {
                    auto v101 = v16;
                    auto v103 = (v15 / 2u);
                    auto v102 = (v103 * 8u);
                    auto v100 = (v101 + v102);
                    auto v99 = (v100 + v8);
                    auto v104 = (v15 % 2u);
                    auto v98 = (v99 + v104);
                    auto v97 = (v98 > v9);
                    if (v97) {
                        a[v15]=-INFINITY;
                    }
                }
            }
            auto v48 = (v6 / 16u);
            auto v106 = (v6 % 16u);
            auto v49 = (v106 * 8u);
            auto v50 = 0u;
            #pragma clang loop unroll(full)
            for (; v50 < 2u; v50 += 1u) {
                auto v110 = (v50 * 128u);
                auto v108 = (v49 + v110);
                auto v113 = (v16 + v48);
                auto v112 = (v113 * 512u);
                auto v111 = (v12 + v112);
                auto v109 = (v111 + v108);
                auto v115 = (v48 * 264u);
                auto v114 = (v115 + v108);
                *(threadgroup half4*)(cache+v114)=*(device const half4*)(v+v109);
                auto v119 = (v48 * 264u);
                auto v118 = (v119 + v108);
                auto v117 = (v118 + 4u);
                auto v120 = (v109 + 4u);
                *(threadgroup half4*)(cache+v117)=*(device const half4*)(v+v120);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto v123 = v13;
            auto v126 = float(a[0u]);
            auto v127 = float(a[1u]);
            auto v125 = max(v126,v127);
            auto v129 = float(a[2u]);
            auto v130 = float(a[3u]);
            auto v128 = max(v129,v130);
            auto v124 = max(v125,v128);
            auto v51 = max(v123,v124);
            auto v132 = v51;
            auto v133 = simd_shuffle_xor(v51,ushort(1u));
            auto v131 = max(v132,v133);
            v51 = v131;
            auto v135 = v51;
            auto v136 = simd_shuffle_xor(v51,ushort(8u));
            auto v134 = max(v135,v136);
            v51 = v134;
            auto v137 = (v13 - v51);
            auto v52 = fast::exp2(v137);
            a=fast::exp2(a-v51),reinterpret_cast<thread float2&>(lo.thread_elements())=a.xy,reinterpret_cast<thread float2&>(hi.thread_elements())=a.zw;
            auto v139 = float(a[0u]);
            auto v140 = float(a[1u]);
            auto v53 = (v139 + v140);
            auto v141 = float(a[2u]);
            auto v142 = float(a[3u]);
            auto v54 = (v141 + v142);
            auto v143 = v53;
            auto v144 = simd_shuffle_xor(v53,ushort(1u));
            v53 = (v143 + v144);
            auto v145 = v54;
            auto v146 = simd_shuffle_xor(v54,ushort(1u));
            v54 = (v145 + v146);
            auto v147 = v53;
            auto v148 = simd_shuffle_xor(v53,ushort(8u));
            v53 = (v147 + v148);
            auto v149 = v54;
            auto v150 = simd_shuffle_xor(v54,ushort(8u));
            v54 = (v149 + v150);
            auto v152 = v14;
            auto v153 = (v53 + v54);
            auto v151 = metal::fma(v152, v52, v153);
            v14 = v151;
            auto v154 = v51;
            v13 = v154;
            v15 = 0u;
            #pragma clang loop unroll(full)
            for (; v15 < 16u; v15 += 1u) {
                reinterpret_cast<thread float2&>(acc.thread_elements())=result[v15]*v52;
                auto v160 = (v7 * 264u);
                auto v161 = (v4 * 128u);
                auto v159 = (v160 + v161);
                auto v162 = (v15 * 8u);
                auto v158 = (v159 + v162);
                auto v157 = (v158 + v8);
                reinterpret_cast<thread half2&>(v0.thread_elements())=*(threadgroup half2*)(cache+v157),reinterpret_cast<thread half2&>(v1.thread_elements())=*(threadgroup half2*)(cache+v157+8*264);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(acc,lo,v0,acc),simdgroup_multiply_accumulate(acc,hi,v1,acc);
                result[v15]=reinterpret_cast<thread float2&>(acc.thread_elements());
            }
            v16 = (v16 + 16u);
        } else {
            break;
        }
    }
    v15 = 0u;
    #pragma clang loop unroll(full)
    for (; v15 < 16u; v15 += 1u) {
        auto v169 = (v15 * 8u);
        auto v168 = (v10 + v169);
        *(device half2*)(out+v168)=half2(result[v15]/v14);
    }
)msl";
// Generated from gdn_prepare.rt, SHA-256 c9e96416ef8880b92d1e236f72d512c2b9dd8e93ba9c0f344c84e3c7ae2410e2
inline constexpr char gdn_prepare[] = R"msl(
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
)msl";
// Generated from gdn_projection.rt, SHA-256 3f4e911b1def81228f45cc43d0b486082e85c41e549abea73d3028c07b968c3f
inline constexpr char gdn_projection[] = R"msl(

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
)msl";
// Generated from gqa_blocks.rt, SHA-256 5aee1bc382bc8dbf76a033878fd618bfb8e3e662e9fd8e38fecc6034baafcbcc
inline constexpr char gqa_blocks[] = R"msl(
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
)msl";
// Generated from gqa_finish.rt, SHA-256 9112cb985daa2e63e245f3300527438867d299e06dd3dc3a3f1f304764387fb7
inline constexpr char gqa_finish[] = R"msl(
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
        auto v18 = fast::exp(v19);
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
            auto v40 = fast::exp(v41);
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
                auto v48 = fast::exp(v50);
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
)msl";
// Generated from gqa_scan.rt, SHA-256 56730a10f498a1b505dd6965da3b3f7ed11baae5875c806bb4c11570eef3c553
inline constexpr char gqa_scan[] = R"msl(
float q[8];
    auto v9 = (row % d.rows);
    auto v13 = (start + v9);
    auto v10 = (v13 + 1u);
    auto v11 = 0u;
    #pragma clang loop unroll(full)
    for (; v11 < 8u; v11 += 1u) {
        auto v15 = v11;
        auto v20 = (row * 256u);
        auto v21 = (lane * 8u);
        auto v19 = (v20 + v21);
        auto v18 = (v19 + v11);
        auto v17 = float(query[v18]);
        auto v16 = (v17 * as_type<float>(1031798784u));
        q[v15]=v16;
    }
    auto v24 = (row / d.rows);
    auto v23 = (v24 / 8u);
    k+=v23*d.kh; v+=v23*d.vh;
    auto v26 = (d.masked == 2u);
    if (v26) {
        auto v31 = (stride / 4u);
        auto v30 = (v31 + 257u);
        auto v29 = (v9 * v30);
        auto v32 = (stride / 4u);
        auto v27 = (v29 + v32);
        auto v33 = (task / 256u);
        auto v28 = (v33 & 1023u);
        v11 = 0u;
        while (true) {
            auto v35 = v11;
            auto v36 = (task / 262144u);
            auto v34 = (v35 < v36);
            if (v34) {
                auto v40 = (v28 + v11);
                auto v39 = uint(reinterpret_cast<device const ushort*>(reinterpret_cast<device const uint*>(mask)+v27)[v40]);
                auto v38 = (v39 * 4u);
                auto v41 = (part % 4u);
                auto v37 = (v38 + v41);
                auto v42 = (v37 < v10);
                if (v42) {
                    visit(q,k,v,d,v37,lane);
                }
                v11 = (v11 + 1u);
            } else {
                break;
            }
        }
        return;
    }
    auto v12 = part;
    while (v12 < v10) {
        auto v45 = (d.masked == 0u);
        if (v45) {
            visit(q,k,v,d,v12,lane);
        } else {
            auto v49 = (v9 * d.length);
            auto v48 = (v49 + v12);
            auto v47 = mask[v48];
            if (v47) {
                visit(q,k,v,d,v12,lane);
            }
        }
        v12 = (v12 + stride);
    }
)msl";
// Generated from gqa_visit.rt, SHA-256 da33d74698423a5cff0807a22d76ad48094d0b6a21e4beffd1dc17d429addbc3
inline constexpr char gqa_visit[] = R"msl(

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
    auto v8 = fast::exp(v18);
    auto v20 = (v6 - v7);
    auto v9 = fast::exp(v20);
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
)msl";
// Generated from hc_activate.rt, SHA-256 954f1dca3c0fb61be428711f464d022868feb79ed1cb18373d070be30cbb5f1f
inline constexpr char hc_activate[] = R"msl(

    auto v3 = float(down[thread_position_in_grid.x]);
    auto v2 = (v3 * as_type<float>(1048576000u));
    auto v1 = float(half(v2));
    auto v5 = float(hc_gate(half(v1)));
    auto v4 = (v1 * v5);
    activated[thread_position_in_grid.x]=half(v4);
)msl";
// Generated from hc_combine.rt, SHA-256 03cc140db55315c37e41d80d8cd2e487c91227c45537a0039ccdffc619995d40
inline constexpr char hc_combine[] = R"msl(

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
)msl";
// Generated from hc_down.rt, SHA-256 d41a592319d039a5eddb37deab1443d3efb2364eb8c226ebc012e29361a692de
inline constexpr char hc_down[] = R"msl(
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
            auto v22 = (v14 * uint(BITS));
            auto v21 = (v22 / 8u);
            auto v23 = (v14 / uint(GS));
            auto v20 = hc_qdot<VPT,BITS>(wq+v21,xv,float(sp[v23]),float(bp[v23]),v11);
            result[v19]+=v20;
        }
        auto v25 = v8;
        auto v26 = (uint(VPT) * 32u);
        v8 = (v25 + v26);
    }
    auto v9 = 0u;
    for (; v9 < uint(OUT); v9 += 1u) {
        auto v29 = result[v9];
        auto v28 = simd_sum(v29);
        auto v30 = (lane == 0u);
        if (v30) {
            auto v32 = (destination + first);
            auto v31 = (v32 + v9);
            pp[v31]=v28;
        }
    }
)msl";
// Generated from hc_injection.rt, SHA-256 ac4242b781522bb16cdb9f02acb0020743c03146f9fba3a50e30e5d6eaa2b3e7
inline constexpr char hc_injection[] = R"msl(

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
)msl";
// Generated from hc_mix.rt, SHA-256 f3552088b55a4cb144eb1e5b904e5b63e7356b98630b7860e622dad80eac4807
inline constexpr char hc_mix[] = R"msl(
threadgroup T acts[R]; threadgroup float q[NO * (NC + 1)]; float xv[CH];
    auto v16 = (uint(NO) / 4u);
    auto v8 = (threadgroup_position_in_grid.y * v16);
    auto v9 = (thread_index_in_threadgroup % 4u);
    auto v17 = (thread_index_in_threadgroup / 4u);
    auto v10 = (v8 + v17);
    auto v11 = as_type<float>(0u);
    auto v18 = (thread_index_in_threadgroup < uint(NO));
    if (v18) {
        auto v22 = (threadgroup_position_in_grid.z * 8192u);
        auto v23 = (v9 * 2048u);
        auto v21 = (v22 + v23);
        auto v20 = (v21 + v10);
        auto v19 = float(xn[v20]);
        v11 = v19;
    }
    auto v24 = (threadgroup_position_in_grid.z * 4u);
    auto v12 = (v24 * 260u);
    auto v25 = (thread_index_in_threadgroup < 256u);
    if (v25) {
        auto v26 = (v12 + thread_index_in_threadgroup);
        auto v31 = parts[v26];
        auto v33 = (v26 + 260u);
        auto v32 = parts[v33];
        auto v30 = (v31 + v32);
        auto v35 = (v26 + 520u);
        auto v34 = parts[v35];
        auto v29 = (v30 + v34);
        auto v37 = (v26 + 780u);
        auto v36 = parts[v37];
        auto v28 = (v29 + v36);
        auto v27 = (v28 / as_type<float>(1082130432u));
        auto v40 = metal::exp(-v27);
        auto v39 = (as_type<float>(1065353216u) + v40);
        auto v38 = (v27 / v39);
        acts[thread_index_in_threadgroup]=T(v38);
    }
    auto v42 = (uint(INJ) == 1u);
    if (v42) {
        auto v43 = (threadgroup_position_in_grid.y == 0u);
        if (v43) {
            auto v44 = (thread_index_in_threadgroup < 4u);
            if (v44) {
                auto v47 = (v12 + 256u);
                auto v45 = (v47 + thread_index_in_threadgroup);
                auto v51 = parts[v45];
                auto v53 = (v45 + 260u);
                auto v52 = parts[v53];
                auto v50 = (v51 + v52);
                auto v55 = (v45 + 520u);
                auto v54 = parts[v55];
                auto v49 = (v50 + v54);
                auto v57 = (v45 + 780u);
                auto v56 = parts[v57];
                auto v48 = (v49 + v56);
                auto v46 = (v48 / as_type<float>(1082130432u));
                auto v59 = (threadgroup_position_in_grid.z * 4u);
                auto v58 = (v59 + thread_index_in_threadgroup);
                auto v62 = metal::exp(-v46);
                auto v61 = (as_type<float>(1065353216u) + v62);
                auto v60 = (as_type<float>(1073741824u) / v61);
                inj[v58]=T(v60);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v13 = (thread_index_in_threadgroup % uint(NC));
    auto v14 = (v13 * uint(CH));
    float sum=hc_load_vector_tg<T,CH,BITS_U>(acts+v14,xv);
    auto v15 = (thread_index_in_threadgroup / uint(NC));
    while (v15 < uint(NO)) {
        auto v67 = (uint(NO) / 4u);
        auto v72 = (v15 / v67);
        auto v71 = (v72 * 2048u);
        auto v70 = (v71 + v8);
        auto v73 = (v15 % v67);
        auto v68 = (v70 + v73);
        auto v74 = (v14 / 64u);
        auto v69 = hc_qdot<CH,BITS_U>((device const uchar*)up_w+v68*ROW_BYTES+v14*BP/PF,xv,float(up_s[v68*GROUPS_R+v74]),float(up_b[v68*GROUPS_R+v74]),sum);
        auto v77 = v15;
        auto v78 = (uint(NC) + 1u);
        auto v76 = (v77 * v78);
        auto v75 = (v76 + v13);
        q[v75]=v69;
        auto v80 = v15;
        auto v81 = (uint(TGS) / uint(NC));
        v15 = (v80 + v81);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v83 = (thread_index_in_threadgroup < uint(NO));
    if (v83) {
        auto v90 = (uint(NO) / 4u);
        auto v89 = (v9 * v90);
        auto v91 = (thread_index_in_threadgroup / 4u);
        auto v88 = (v89 + v91);
        auto v92 = (uint(NC) + 1u);
        auto v84 = (v88 * v92);
        auto v85 = as_type<float>(0u);
        auto v86 = 0u;
        for (; v86 < uint(NC); v86 += 1u) {
            auto v94 = v85;
            auto v96 = (v84 + v86);
            auto v95 = q[v96];
            v85 = (v94 + v95);
        }
        auto v99 = metal::exp(-v85);
        auto v98 = (as_type<float>(1065353216u) + v99);
        auto v97 = (as_type<float>(1065353216u) / v98);
        auto v87 = (v97 * v11);
        auto v100 = v87;
        auto v101 = simd_shuffle_down(v87,ushort(1u));
        v87 = (v100 + v101);
        auto v102 = v87;
        auto v103 = simd_shuffle_down(v87,ushort(2u));
        v87 = (v102 + v103);
        auto v104 = (v9 == 0u);
        if (v104) {
            auto v106 = (threadgroup_position_in_grid.z * 2048u);
            auto v105 = (v106 + v10);
            auto v107 = (v87 / as_type<float>(1082130432u));
            mixed[v105]=T(v107);
        }
    }
)msl";
// Generated from hc_norm.rt, SHA-256 62f5d6ac4d3c07a3e6a02edf9ef8abfba4e4fc0a1f93eb668ea5af770f2af4ed
inline constexpr char hc_norm[] = R"msl(
threadgroup T xs[H]; threadgroup float npart[8]; float hidden[8], weights[8]; T mine=T(0);
    auto v12 = (s * 2048u);
    auto v6 = (v12 + t);
    auto v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 8u; v7 += 1u) {
        auto v14 = v7;
        auto v17 = (v7 * 256u);
        auto v16 = (v6 + v17);
        auto v15 = float(w[v16]);
        weights[v14]=v15;
    }
    auto v8 = as_type<float>(0u);
    v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 8u; v7 += 1u) {
        auto v23 = (row * 8192u);
        auto v22 = (v23 + v6);
        auto v24 = (v7 * 256u);
        auto v21 = (v22 + v24);
        auto v20 = float(x[v21]);
        hidden[v7]=v20;
        auto v26 = v8;
        auto v27 = (v20 * v20);
        v8 = (v26 + v27);
    }
    auto v9 = simd_sum(v8);
    auto v28 = (lane == 0u);
    if (v28) {
        npart[sg]=v9;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v10 = as_type<float>(0u);
    v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 8u; v7 += 1u) {
        auto v32 = v10;
        auto v33 = npart[v7];
        v10 = (v32 + v33);
    }
    auto v34 = (v10 / as_type<float>(1157627904u));
    auto v11 = metal::rsqrt(v34+eps);
    v7 = 0u;
    #pragma clang loop unroll(full)
    for (; v7 < 8u; v7 += 1u) {
        auto v37 = (v7 * 256u);
        auto v36 = (t + v37);
        auto v40 = hidden[v7];
        auto v39 = (v40 * v11);
        auto v42 = weights[v7];
        auto v41 = (as_type<float>(1065353216u) + v42);
        auto v38 = (v39 * v41);
        xs[v36]=T(v38);
        auto v44 = (v7 == g);
        if (v44) {
            mine=xs[v36];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
)msl";
// Generated from hc_residual.rt, SHA-256 2f586243e3abff48efd56f8be89c518abaed855673436b9910ced7e645c1586c
inline constexpr char hc_residual[] = R"msl(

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
)msl";
// Generated from kv_read.rt, SHA-256 2de7c78446aad53b16a4a37f646687fbafff0b54f110b7197716dd97ab978206
inline constexpr char kv_read[] = R"msl(

    auto v2 = (uint(KV8) == 1u);
    if (v2) {
        auto v4 = (i / 32u);
        auto v3 = (128u + v4);
        value=Value(reinterpret_cast<device const Code*>(row)[i/width])*row[v3];
    } else {
        value=reinterpret_cast<device const Value*>(row)[i/width];
    }
)msl";
// Generated from label_probabilities.rt, SHA-256 fb4dfb43c663b0d0246159970da183cce30f4d99cec3e179448c09b81626b0dc
inline constexpr char label_probabilities[] = R"msl(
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
)msl";
// Generated from long_prob.rt, SHA-256 7984df8c529bb622ba713f54f9b5fb4edf94af4f306e76dd100d428bb3b5de70
inline constexpr char long_prob[] = R"msl(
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
        auto v25 = fast::exp(v26);
        v7 = (v24 * v25);
        v14 = 0u;
        #pragma clang loop unroll(full)
        for (; v14 < 4u; v14 += 1u) {
            auto v28 = v7;
            auto v31 = float(values[v14]);
            auto v30 = (v31 - v13);
            auto v29 = fast::exp(v30);
            v7 = (v28 + v29);
        }
        auto v32 = v13;
        v6 = v32;
    }
    auto v9 = simd_max(v6);
    auto v34 = v7;
    auto v36 = (v6 - v9);
    auto v35 = fast::exp(v36);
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
    auto v45 = fast::exp(v46);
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
                auto v56 = fast::exp(v57);
                auto v55 = (v56 * v11);
                prob[v53]=half(v55);
            }
        }
    }
)msl";
// Generated from merge_qkv.rt, SHA-256 e6725f2befcf87413d29dd39f628f1562b34995bf7db24cd275d833edbf8ff39
inline constexpr char merge_qkv[] = R"msl(
float4 a=0,b=0;
    auto v3 = (row * d.parts);
    auto v4 = (v3 + d.parts);
    auto v5 = -FLT_MAX;
    auto v6 = (v3 + lane);
    for (; v6 < v4; v6 += 32u) {
        auto v11 = v5;
        auto v12 = stats[v6].x;
        auto v10 = max(v11,v12);
        v5 = v10;
    }
    auto v13 = simd_max(v5);
    v5 = v13;
    auto v7 = as_type<float>(0u);
    v6 = (v3 + lane);
    for (; v6 < v4; v6 += 32u) {
        auto v18 = stats[v6].x;
        auto v17 = (v18 - v5);
        auto v16 = fast::exp(v17);
        auto v19 = stats[v6].y;
        auto v15 = metal::fma(v16, v19, v7);
        v7 = v15;
    }
    auto v20 = simd_sum(v7);
    auto v8 = (as_type<float>(1065353216u) / v20);
    v6 = v3;
    for (; v6 < v4; v6 += 1u) {
        auto v23 = (v6 * 256u);
        auto v24 = (lane * 8u);
        auto v22 = (v23 + v24);
        auto v27 = stats[v6].x;
        auto v26 = (v27 - v5);
        auto v25 = fast::exp(v26);
        a+=v25*(*(device const float4*)(partials+v22)),b+=v25*(*(device const float4*)(partials+v22+4));
    }
    auto v30 = (row * 256u);
    auto v31 = (lane * 8u);
    auto v29 = (v30 + v31);
    *(device half4*)(out+v29)=half4(a*v8),*(device half4*)(out+v29+4)=half4(b*v8);
)msl";
// Generated from normalized_embedding.rt, SHA-256 3bd3f7e878fde982d2e03f1d58583cee34e9d6c33527bc0d13bfe7c8e49a4bfa
inline constexpr char normalized_embedding[] = R"msl(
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
)msl";
// Generated from order_blocks.rt, SHA-256 dfb494adf507b97a28a6619376ac78b8020ac4c5d8c3ccf3ccd527a78774ac98
inline constexpr char order_blocks[] = R"msl(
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
)msl";
// Generated from packed_swiglu.rt, SHA-256 85cbb9f8b2dc685b83f759f5d0716358b1b8878ad81ecc6a52ed88f72ec0ebab
inline constexpr char packed_swiglu[] = R"msl(

    auto v3 = (i / 128u);
    auto v2 = (v3 * 128u);
    auto v1 = (i + v2);
    auto v4 = (v1 + 128u);
    result[i]=activate(pair[v1],pair[v4]);
)msl";
// Generated from partition_index.rt, SHA-256 4c5c9bfa834b374d3b015000b1bee72b44031ec0a2befe2130953132ae449a07
inline constexpr char partition_index[] = R"msl(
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
)msl";
// Generated from ple_gate.rt, SHA-256 43d6981a32fc076c5674362a215a37a155d24edca1db921632ed1ab9fed187bc
inline constexpr char ple_gate[] = R"msl(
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
)msl";
// Generated from ple_temporal.rt, SHA-256 98190626e50c62d4c39db78d2637f74dd76e3152fd1a3b872d885c22dd6e6672
inline constexpr char ple_temporal[] = R"msl(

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
)msl";
// Generated from pool_keys.rt, SHA-256 d580bca8da99b888b933a89d69cc9faed2ca225d8c6b99c1b55cb88f16665ac3
inline constexpr char pool_keys[] = R"msl(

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
)msl";
// Generated from prompt_prob.rt, SHA-256 fec27e530a9f8deca74ef0dfac930bb0a0f950647bf5c0e0b909d25d63ceb78a
inline constexpr char prompt_prob[] = R"msl(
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
        auto v31 = fast::exp(v32);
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
)msl";
// Generated from prompt_product.rt, SHA-256 bcd1b244b09b6729556f6b431a3e4c29ca92a8dfb5b0d6c271509549730652eb
inline constexpr char prompt_product[] = R"msl(
auto a=make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto b=a,c=a,e=a;
    simdgroup_half8x8 l0,l1,r0,r1;
    auto v21 = (tile.y * 16u);
    auto v23 = (lane & 16u);
    auto v22 = (v23 / 4u);
    auto v20 = (v21 + v22);
    auto v25 = (lane / 2u);
    auto v24 = (v25 & 3u);
    auto v10 = (v20 + v24);
    auto v27 = (tile.x * 16u);
    auto v29 = (lane / 2u);
    auto v28 = (v29 & 4u);
    auto v26 = (v27 + v28);
    auto v31 = (lane & 1u);
    auto v30 = (2u * v31);
    auto v11 = (v26 + v30);
    auto v12 = d.length;
    auto v13 = 256u;
    auto v14 = d.value_head;
    auto v15 = d.value_row;
    auto v32 = (uint(scores) != 0u);
    if (v32) {
        v12 = 256u;
        v13 = d.length;
        v15 = 256u;
        auto v33 = (uint(KV8) != 0u);
        if (v33) {
            v15 = 136u;
        }
        v14 = (d.length * v15);
    }
    auto v34 = (tile.z / 8u);
    auto v16 = (v34 * v14);
    auto v35 = (v12 / 16u);
    auto v17 = (v35 * 16u);
    auto v18 = 0u;
    auto v36 = (v17 != v12);
    if (v36) {
        v18 = 16u;
    }
    auto v19 = 0u;
    while (true) {
        auto v38 = v19;
        auto v39 = (v17 + v18);
        auto v37 = (v38 < v39);
        if (v37) {
            auto v40 = (v19 - v18);
            auto v42 = (v19 < v18);
            if (v42) {
                v40 = (v17 + v19);
            }
            auto v41 = 0u;
            #pragma clang loop unroll(full)
            for (; v41 < 2u; v41 += 1u) {
                auto v48 = v40;
                auto v49 = (v11 % 8u);
                auto v47 = (v48 + v49);
                auto v44 = (v47 + v41);
                auto v50 = v40;
                auto v51 = (v10 % 8u);
                auto v45 = (v50 + v51);
                auto v46 = 0u;
                #pragma clang loop unroll(full)
                for (; v46 < 2u; v46 += 1u) {
                    auto v55 = (8u * v46);
                    auto v53 = (v10 + v55);
                    auto v57 = (8u * v46);
                    auto v56 = (v11 + v57);
                    auto v54 = (v56 + v41);
                    if (v46) l1.thread_elements()[v41]=0.h; else l0.thread_elements()[v41]=0.h;
                    auto v59 = (v44 < v12);
                    if (v59) {
                        auto v60 = (v53 < d.rows);
                        if (v60) {
                            auto v61 = v46;
                            auto v62 = v41;
                            auto v66 = (tile.z * d.rows);
                            auto v65 = (v66 + v53);
                            auto v64 = (v65 * v12);
                            auto v63 = (v64 + v44);
                            if (v61) l1.thread_elements()[v62]=scores?x[v63]*0.0625h:x[v63]; else l0.thread_elements()[v62]=scores?x[v63]*0.0625h:x[v63];
                        }
                    }
                    if (v46) r1.thread_elements()[v41]=0.h; else r0.thread_elements()[v41]=0.h;
                    auto v69 = (uint(scores) != 0u);
                    if (v69) {
                        auto v70 = (v54 < v13);
                        if (v70) {
                            auto v71 = v46;
                            auto v72 = v41;
                            auto v74 = (v54 * v15);
                            auto v73 = (v16 + v74);
                            if (v71) r1.thread_elements()[v72]=kv_read(weights+v73,v45); else r0.thread_elements()[v72]=kv_read(weights+v73,v45);
                        }
                    } else {
                        auto v76 = (v45 < v12);
                        if (v76) {
                            auto v77 = v46;
                            auto v78 = v41;
                            auto v80 = (v45 * v15);
                            auto v79 = (v16 + v80);
                            if (v77) r1.thread_elements()[v78]=kv_read(weights+v79,v54); else r0.thread_elements()[v78]=kv_read(weights+v79,v54);
                        }
                    }
                }
            }
            simdgroup_multiply_accumulate(a,l0,r0,a),simdgroup_multiply_accumulate(b,l0,r1,b),simdgroup_multiply_accumulate(c,l1,r0,c),simdgroup_multiply_accumulate(e,l1,r1,e);
            v19 = (v19 + 8u);
        } else {
            break;
        }
    }
    v19 = 0u;
    #pragma clang loop unroll(full)
    for (; v19 < 2u; v19 += 1u) {
        auto v85 = (v19 * 8u);
        auto v84 = (v10 + v85);
        auto v86 = (v84 < d.rows);
        if (v86) {
            auto v87 = 0u;
            #pragma clang loop unroll(full)
            for (; v87 < 2u; v87 += 1u) {
                auto v89 = 0u;
                #pragma clang loop unroll(full)
                for (; v89 < 2u; v89 += 1u) {
                    auto v92 = (v11 + v87);
                    auto v93 = (v89 * 8u);
                    auto v91 = (v92 + v93);
                    auto v94 = (v91 < v13);
                    if (v94) {
                        auto v97 = (v84 * v13);
                        auto v95 = (v97 + v91);
                        auto v96 = (v19?(v89?e.thread_elements()[v87]:c.thread_elements()[v87]):(v89?b.thread_elements()[v87]:a.thread_elements()[v87]));
                        auto v98 = (uint(scores) != 0u);
                        if (v98) {
                            auto v99 = 0u;
                            auto v102 = (d.length - d.rows);
                            auto v101 = (v102 + v84);
                            auto v100 = (v91 <= v101);
                            if (v100) {
                                v99 = 1u;
                            }
                            auto v104 = uint(mask?mask[v95]:bool(v99));
                            auto v103 = (v104 == 0u);
                            if (v103) {
                                auto v105 = -INFINITY;
                                v96 = v105;
                            }
                        }
                        auto v108 = (tile.z * d.rows);
                        auto v107 = (v108 * v13);
                        auto v106 = (v107 + v95);
                        y[v106]=half(v96);
                    }
                }
            }
        }
    }
)msl";
// Generated from prompt_router.rt, SHA-256 a5e17cad5d5f5ea3c73c41b6cbc4bcdef6e337da0ca633a281c5b4be92120ec2
inline constexpr char prompt_router[] = R"msl(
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
)msl";
// Generated from prompt_sum.rt, SHA-256 7119c081abf31053a762c3bf45af901422d68d601369add5d3b22285888bc4ac
inline constexpr char prompt_sum[] = R"msl(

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
)msl";
// Generated from radix_select.rt, SHA-256 29c3bb66da4d4b5ea83042eb3e81792570ea51bf9d8684a74eed78ef44fd0838
inline constexpr char radix_select[] = R"msl(
threadgroup atomic_uint histogram[256];
    threadgroup uint cutoff,needed;
    threadgroup uint2 counts[8];
    uint dst,first;
    auto v20 = (uint(start) + row);
    auto v19 = (v20 + 1u);
    auto v9 = (v19 / 4u);
    auto v10 = v9;
    auto v21 = (capacity / 4u);
    auto v11 = (row * v21);
    auto v12 = (row * 512u);
    auto v13 = 0u;
    auto v22 = (local_pass != 0u);
    if (v22) {
        v13 = (tx * tile);
        auto v23 = (v13 >= v9);
        if (v23) {
            return;
        }
        v10 = (v9 - v13);
        auto v24 = (v10 > tile);
        if (v24) {
            v10 = tile;
        }
        auto v26 = (row * tiles);
        auto v25 = (v26 + tx);
        v12 = (v25 * 512u);
        v11 = (v11 + v13);
    }
    auto v27 = (merge_pass != 0u);
    if (v27) {
        auto v28 = (v9 % tile);
        auto v29 = (v28 > 512u);
        if (v29) {
            v28 = 512u;
        }
        auto v31 = (v9 / tile);
        auto v30 = (v31 * 512u);
        v10 = (v30 + v28);
        auto v36 = (capacity / 4u);
        auto v35 = (v36 + tile);
        auto v34 = (v35 - 1u);
        auto v33 = (v34 / tile);
        auto v32 = (row * v33);
        v11 = (v32 * 512u);
        auto v37 = v11;
        v13 = v37;
    }
    base+=v11,dst=v12,first=v13;
    auto v40 = v10;
    auto v41 = (512u + local_pass);
    auto v39 = (v40 < v41);
    if (v39) {
        auto v42 = 512u;
        auto v44 = (local_pass != 0u);
        if (v44) {
            auto v45 = v10;
            v42 = v45;
        }
        auto v43 = lane;
        for (; v43 < v42; v43 += 256u) {
            EMIT(v43,v43);
        }
        return;
    }
    auto v48 = (lane == 0u);
    if (v48) {
        cutoff=0u,needed=512u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v14 = 0u;
    auto v15 = 32u;
    while (v15 > 0u) {
        v15 = (v15 - 8u);
        atomic_store_explicit(histogram+lane,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v52 = lane;
        for (; v52 < v10; v52 += 256u) {
            auto v60 = as_type<uint>(abs(base[v52]));
            auto v62 = (v60 & v14);
            auto v63 = uint(cutoff);
            auto v61 = (v62 == v63);
            if (v61) {
                auto v65 = (v60 >> v15);
                auto v64 = (v65 & 255u);
                atomic_fetch_add_explicit(histogram+v64,1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v68 = (255u - lane);
        auto v53 = atomic_load_explicit(histogram+v68,memory_order_relaxed);
        auto v54 = simd_prefix_exclusive_sum(v53);
        auto v70 = (lane % 32u);
        auto v69 = (v70 == 31u);
        if (v69) {
            auto v71 = (lane / 32u);
            auto v72 = (v54 + v53);
            counts[v71]=uint2(v72,0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v55 = 0u;
        while (true) {
            auto v76 = v55;
            auto v77 = (lane / 32u);
            auto v75 = (v76 < v77);
            if (v75) {
                auto v78 = v54;
                auto v79 = counts[v55].x;
                v54 = (v78 + v79);
                v55 = (v55 + 1u);
            } else {
                break;
            }
        }
        auto v56 = uint(needed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v81 = (v54 < v56);
        if (v81) {
            auto v83 = (v54 + v53);
            auto v82 = (v56 <= v83);
            if (v82) {
                auto v85 = uint(cutoff);
                auto v87 = (255u - lane);
                auto v86 = (v87 << v15);
                auto v84 = (v85 | v86);
                auto v88 = (v56 - v54);
                cutoff=v84,needed=v88;
            }
        }
        auto v90 = v14;
        auto v91 = (255u << v15);
        v14 = (v90 | v91);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto v16 = 0u;
    auto v17 = 0u;
    auto v18 = 0u;
    for (; v18 < v10; v18 += 256u) {
        auto v101 = (v10 - 1u);
        auto v100 = (v101 - v18);
        auto v94 = (v100 - lane);
        auto v95 = 0u;
        auto v96 = 0u;
        auto v102 = (v94 < v10);
        if (v102) {
            auto v103 = as_type<uint>(abs(base[v94]));
            auto v105 = uint(cutoff);
            auto v104 = (v103 > v105);
            if (v104) {
                v95 = 1u;
            }
            auto v107 = uint(cutoff);
            auto v106 = (v103 == v107);
            if (v106) {
                v96 = 1u;
            }
        }
        auto v97 = simd_prefix_exclusive_sum(v95);
        auto v98 = simd_prefix_exclusive_sum(v96);
        auto v109 = (lane % 32u);
        auto v108 = (v109 == 31u);
        if (v108) {
            auto v110 = (lane / 32u);
            auto v111 = (v97 + v95);
            auto v112 = (v98 + v96);
            counts[v110]=uint2(v111,v112);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v97 = (v97 + v16);
        v98 = (v98 + v17);
        auto v99 = 0u;
        #pragma clang loop unroll(full)
        for (; v99 < 8u; v99 += 1u) {
            auto v117 = v99;
            auto v118 = (lane / 32u);
            auto v116 = (v117 < v118);
            if (v116) {
                auto v119 = v97;
                auto v120 = counts[v99].x;
                v97 = (v119 + v120);
                auto v121 = v98;
                auto v122 = counts[v99].y;
                v98 = (v121 + v122);
            }
            auto v123 = v16;
            auto v124 = counts[v99].x;
            v16 = (v123 + v124);
            auto v125 = v17;
            auto v126 = counts[v99].y;
            v17 = (v125 + v126);
        }
        auto v127 = (v95 != 0u);
        if (v127) {
            auto v128 = (511u - v97);
            EMIT(v128,v94);
        }
        auto v130 = (v96 != 0u);
        if (v130) {
            auto v132 = v98;
            auto v133 = uint(needed);
            auto v131 = (v132 < v133);
            if (v131) {
                auto v136 = uint(needed);
                auto v135 = (v136 - 1u);
                auto v134 = (v135 - v98);
                EMIT(v134,v94);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
)msl";
// Generated from recover_state.rt, SHA-256 82beb8f2fb62255a07cfa60bd214077d0f7bdc9e0e1bb42743525a7f9211ed16
inline constexpr char recover_state[] = R"msl(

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
)msl";
// Generated from rms_rows.rt, SHA-256 feb57b78052a75342ea80373961647adae2890de9ef50b29eb485e87e05abdd7
inline constexpr char rms_rows[] = R"msl(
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
)msl";
// Generated from route_permutation.rt, SHA-256 bc2aba25981d03dcfe817aed8902715f011c6c4c9b5188603d34396bf6ded469
inline constexpr char route_permutation[] = R"msl(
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
        auto v12 = atomic_fetch_add_explicit(&cursor[v13],1u,memory_order_relaxed);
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
        experts[v48]=v47;
        auto v50 = (v3 / 8u);
        tokens[v48]=v50;
        inverse[v3]=v48;
    }
)msl";
// Generated from router_gemv.rt, SHA-256 a63f55af3b4140ae51c5bb512e480dfe6b791f0e64a2dc459071b46d2ba1393e
inline constexpr char router_gemv[] = R"msl(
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
)msl";
// Generated from split_qkv.rt, SHA-256 afa0d26aece644103059c3fc3195127be106471937caba1174703fdc0f6413c2
inline constexpr char split_qkv[] = R"msl(
threadgroup half cache[BLOCK*264];
    threadgroup float2 exchange[256*BLOCK/8];
    float2 result[16],score[BLOCK/8];
    simdgroup_float8x8 dot,acc,a;
    simdgroup_half8x8 left,right,b;
    auto v13 = (warp % 2u);
    auto v14 = (warp / 2u);
    auto v31 = (warp * 32u);
    auto v15 = (v31 + lane);
    auto v33 = (lane & 16u);
    auto v32 = (v33 / 4u);
    auto v35 = (lane / 2u);
    auto v34 = (v35 & 3u);
    auto v16 = (v32 + v34);
    auto v37 = (lane / 2u);
    auto v36 = (v37 & 4u);
    auto v39 = (lane & 1u);
    auto v38 = (2u * v39);
    auto v17 = (v36 + v38);
    auto v40 = (tile.y * 4u);
    auto v18 = (v40 + v14);
    auto v19 = (tile.x * d.span);
    auto v41 = (d.len - d.n);
    auto v20 = (v41 + v16);
    auto v21 = v16;
    auto v42 = (v21 >= d.n);
    if (v42) {
        v21 = (d.n - 1u);
    }
    auto v43 = (v13 * 128u);
    auto v22 = (v17 + v43);
    auto v46 = (v18 * d.n);
    auto v45 = (v46 + v21);
    auto v44 = (v45 * 256u);
    auto v23 = (v44 + v22);
    auto v24 = 0u;
    #pragma clang loop unroll(full)
    for (; v24 < 16u; v24 += 1u) {
        result[v24]=0.f;
    }
    auto v25 = -FLT_MAX;
    auto v26 = as_type<float>(0u);
    auto v27 = v19;
    auto v28 = (v19 + d.span);
    auto v49 = (v28 > d.len);
    if (v49) {
        v28 = d.len;
    }
    while (v27 < v28) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v51 = warp;
        for (; v51 < uint(BLOCK); v51 += 8u) {
            v24 = (lane * 8u);
            while (true) {
                auto v59 = v24;
                auto v61 = (lane * 8u);
                auto v60 = (v61 + 8u);
                auto v58 = (v59 < v60);
                if (v58) {
                    auto v63 = (v51 * 264u);
                    auto v62 = (v63 + v24);
                    auto v64 = (v27 + v51);
                    auto v68 = (v18 / 8u);
                    auto v67 = (v68 * d.kh);
                    auto v70 = (v27 + v51);
                    auto v69 = (v70 * d.ks);
                    auto v66 = (v67 + v69);
                    auto v65 = (v66 + v24);
                    *(threadgroup half4*)(cache+v62)=v64<d.len?*(device const half4*)(k+v65):half4(0);
                    v24 = (v24 + 4u);
                } else {
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v52 = 0u;
        while (true) {
            auto v74 = v52;
            auto v75 = (uint(BLOCK) / 8u);
            auto v73 = (v74 < v75);
            if (v73) {
                dot=make_filled_simdgroup_matrix<float,8,8>(0.f);
                v24 = 0u;
                #pragma clang loop unroll(full)
                for (; v24 < 128u; v24 += 8u) {
                    auto v79 = (v23 + v24);
                    reinterpret_cast<thread half2&>(left.thread_elements())=*(device const half2*)(q+v79);
                    auto v78 = 0u;
                    #pragma clang loop unroll(full)
                    for (; v78 < 2u; v78 += 1u) {
                        auto v82 = v78;
                        auto v89 = (8u * v52);
                        auto v88 = (v89 + v17);
                        auto v87 = (v88 + v78);
                        auto v86 = (v87 * 264u);
                        auto v85 = (v86 + v24);
                        auto v84 = (v85 + v16);
                        auto v90 = (v13 * 128u);
                        auto v83 = (v84 + v90);
                        right.thread_elements()[v82]=cache[v83];
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(dot,left,right,dot);
                }
                auto v95 = (v52 * 256u);
                auto v94 = (v95 + v15);
                exchange[v94]=reinterpret_cast<thread float2&>(dot.thread_elements());
                v52 = (v52 + 1u);
            } else {
                break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v53 = v25;
        v52 = 0u;
        while (true) {
            auto v99 = v52;
            auto v100 = (uint(BLOCK) / 8u);
            auto v98 = (v99 < v100);
            if (v98) {
                auto v101 = 0u;
                #pragma clang loop unroll(full)
                for (; v101 < 2u; v101 += 1u) {
                    auto v106 = (v52 * 256u);
                    auto v107 = (v14 * 64u);
                    auto v105 = (v106 + v107);
                    auto v104 = (v105 + lane);
                    auto v103 = ((exchange[v104][v101]+exchange[v104+32][v101])*(M_LOG2E_F/16.f));
                    auto v112 = v27;
                    auto v113 = (8u * v52);
                    auto v111 = (v112 + v113);
                    auto v110 = (v111 + v17);
                    auto v109 = (v110 + v101);
                    auto v108 = (v109 > v20);
                    if (v108) {
                        auto v114 = -FLT_MAX;
                        v103 = v114;
                    }
                    score[v52][v101]=v103;
                }
                auto v117 = v53;
                auto v119 = score[v52][0u];
                auto v120 = score[v52][1u];
                auto v118 = max(v119,v120);
                auto v116 = max(v117,v118);
                v53 = v116;
                v52 = (v52 + 1u);
            } else {
                break;
            }
        }
        v51 = warp;
        for (; v51 < uint(BLOCK); v51 += 8u) {
            v24 = (lane * 8u);
            while (true) {
                auto v123 = v24;
                auto v125 = (lane * 8u);
                auto v124 = (v125 + 8u);
                auto v122 = (v123 < v124);
                if (v122) {
                    auto v127 = (v51 * 264u);
                    auto v126 = (v127 + v24);
                    auto v128 = (v27 + v51);
                    auto v132 = (v18 / 8u);
                    auto v131 = (v132 * d.vh);
                    auto v134 = (v27 + v51);
                    auto v133 = (v134 * d.vs);
                    auto v130 = (v131 + v133);
                    auto v129 = (v130 + v24);
                    *(threadgroup half4*)(cache+v126)=v128<d.len?*(device const half4*)(v+v129):half4(0);
                    v24 = (v24 + 4u);
                } else {
                    break;
                }
            }
        }
        auto v137 = v53;
        auto v138 = simd_shuffle_xor(v53,ushort(1u));
        auto v136 = max(v137,v138);
        v53 = v136;
        auto v140 = v53;
        auto v141 = simd_shuffle_xor(v53,ushort(8u));
        auto v139 = max(v140,v141);
        v53 = v139;
        auto v142 = (v25 - v53);
        auto v54 = fast::exp2(v142);
        auto v55 = as_type<float>(0u);
        v52 = 0u;
        while (true) {
            auto v144 = v52;
            auto v145 = (uint(BLOCK) / 8u);
            auto v143 = (v144 < v145);
            if (v143) {
                auto v151 = score[v52][0u];
                auto v150 = (v151 - v53);
                auto v146 = fast::exp2(v150);
                auto v153 = score[v52][1u];
                auto v152 = (v153 - v53);
                auto v147 = fast::exp2(v152);
                score[v52][0u]=v146;
                score[v52][1u]=v147;
                auto v148 = (v146 + v147);
                auto v156 = simd_shuffle_xor(v148,ushort(1u));
                auto v149 = (v148 + v156);
                auto v157 = v55;
                auto v159 = simd_shuffle_xor(v149,ushort(8u));
                auto v158 = (v149 + v159);
                v55 = (v157 + v158);
                v52 = (v52 + 1u);
            } else {
                break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v161 = metal::fma(v26, v54, v55);
        v26 = v161;
        auto v162 = v53;
        v25 = v162;
        v24 = 0u;
        #pragma clang loop unroll(full)
        for (; v24 < 16u; v24 += 1u) {
            reinterpret_cast<thread float2&>(acc.thread_elements())=result[v24]*v54;
            v52 = 0u;
            while (true) {
                auto v166 = v52;
                auto v167 = (uint(BLOCK) / 8u);
                auto v165 = (v166 < v167);
                if (v165) {
                    reinterpret_cast<thread float2&>(a.thread_elements())=score[v52];
                    auto v173 = (v52 * 8u);
                    auto v172 = (v173 + v16);
                    auto v171 = (v172 * 264u);
                    auto v174 = (v24 * 8u);
                    auto v170 = (v171 + v174);
                    auto v169 = (v170 + v22);
                    reinterpret_cast<thread half2&>(b.thread_elements())=*(threadgroup half2*)(cache+v169);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(acc,a,b,acc);
                    v52 = (v52 + 1u);
                } else {
                    break;
                }
            }
            result[v24]=reinterpret_cast<thread float2&>(acc.thread_elements());
        }
        v27 = (v27 + uint(BLOCK));
    }
    auto v179 = (v16 >= d.n);
    if (v179) {
        return;
    }
    auto v182 = (v18 * d.n);
    auto v181 = (v182 + v16);
    auto v180 = (v181 * d.parts);
    auto v29 = (v180 + tile.x);
    auto v30 = 1u;
    auto v183 = (v19 > v20);
    if (v183) {
        v30 = 0u;
        v26 = as_type<float>(0u);
    }
    auto v185 = (v17 + v13);
    auto v184 = (v185 == 0u);
    if (v184) {
        stats[v29]=float2(v25*M_LN2_F,v26);
    }
    v24 = 0u;
    #pragma clang loop unroll(full)
    for (; v24 < 16u; v24 += 1u) {
        auto v190 = (v29 * 256u);
        auto v189 = (v190 + v22);
        auto v191 = (v24 * 8u);
        auto v188 = (v189 + v191);
        *(device float2*)(partials+v188)=v30?result[v24]:float2(0);
    }
)msl";
// Generated from token_streams.rt, SHA-256 6ef758c8dfdec3017666e8315fc05be2ebf49457fe22b41d9e6b3bcff6fee1f5
inline constexpr char token_streams[] = R"msl(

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
)msl";
}
