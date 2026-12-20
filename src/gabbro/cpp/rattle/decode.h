#pragma once
namespace rattle {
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
    while (true) {
        auto v17 = (v12 < uint(INPUTS));
        if (v17) {
            auto v18 = 0u;
            while (true) {
                auto v20 = (v18 < uint(TILE));
                if (v20) {
                    auto v21 = v18;
                    auto v25 = (group.y * uint(TILE));
                    auto v24 = (v25 + v18);
                    auto v23 = (v24 * uint(INPUTS));
                    auto v22 = (v23 + v12);
                    sum[v21]=hc_load_vector<half,width,BITS>(x+v22,v[v21]);
                    v18 = (v18 + 1u);
                } else {
                    break;
                }
            }
            auto v19 = 0u;
            while (true) {
                auto v27 = (v19 < uint(columns));
                if (v27) {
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
                    while (true) {
                        auto v43 = (v18 < uint(TILE));
                        if (v43) {
                            acc[v18][v19]+=hc_qdot<width,BITS>(weights+v30,v[v18],scales[v29],biases[v29],sum[v18]);
                            v18 = (v18 + 1u);
                        } else {
                            break;
                        }
                    }
                    v19 = (v19 + 1u);
                } else {
                    break;
                }
            }
            auto v45 = v12;
            auto v46 = (32u * width);
            v12 = (v45 + v46);
        } else {
            break;
        }
    }
    auto v13 = 0u;
    while (true) {
        auto v47 = (v13 < uint(TILE));
        if (v47) {
            auto v48 = 0u;
            while (true) {
                auto v49 = (v48 < uint(columns));
                if (v49) {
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
                            logits[v55]=half(v50);
                        }
                    }
                    v48 = (v48 + 1u);
                } else {
                    break;
                }
            }
            v13 = (v13 + 1u);
        } else {
            break;
        }
    }
)msl";
// Generated from combine_routes.rt, SHA-256 4d8d7a1442f5fe5cf893d3746fe44ed13ad9d3ab86c6b55ff2ec82b7e75291ad
inline constexpr char combine_routes[] = R"msl(
float sums[4]={};
#if SORTED
#define route_position(index) inverse[index]
#else
#define route_position(index) (index)
#endif
    auto v2 = 0u;
    while (true) {
        auto v3 = (v2 < 8u);
        if (v3) {
            auto v8 = (thread_position_in_grid.y * 8u);
            auto v4 = (v8 + v2);
            auto v10 = route_position(v4);
            auto v9 = (v10 * 2048u);
            auto v11 = (thread_position_in_grid.x * 4u);
            auto v5 = (v9 + v11);
            auto v6 = float(scores[v4]);
            auto v7 = 0u;
            while (true) {
                auto v12 = (v7 < 4u);
                if (v12) {
                    auto v16 = (v5 + v7);
                    auto v15 = float(values[v16]);
                    auto v14 = (v15 * v6);
                    auto v13 = float(half(v14));
                    auto v17 = v7;
                    auto v20 = sums[v7];
                    auto v19 = (v20 + v13);
                    auto v18 = float(half(v19));
                    sums[v17]=v18;
                    v7 = (v7 + 1u);
                } else {
                    break;
                }
            }
            v2 = (v2 + 1u);
        } else {
            break;
        }
    }
    v2 = 0u;
    while (true) {
        auto v22 = (v2 < 4u);
        if (v22) {
            auto v25 = (thread_position_in_grid.y * 2048u);
            auto v26 = (thread_position_in_grid.x * 4u);
            auto v24 = (v25 + v26);
            auto v23 = (v24 + v2);
            auto v27 = sums[v2];
            result[v23]=half(v27);
            v2 = (v2 + 1u);
        } else {
            break;
        }
    }
)msl";
// Generated from expert_down.rt, SHA-256 40e0ac8b7ef40e32ec7166b31b860bf605463cc89734dde26d43454fac443c58
inline constexpr char expert_down[] = R"msl(
threadgroup T part[NPART * RPS];
float result[RPS];
    auto v5 = (threadgroup_position_in_grid.y % uint(M));
    auto v8 = (threadgroup_position_in_grid.y / uint(M));
    auto v6 = (v8 * uint(RPS));
    auto v7 = (v5 * 4609u);
    auto v9 = (simdgroup_index_in_threadgroup == 8u);
    if (v9) {
        auto v10 = (v7 + 4096u);
        sd::qmv_rows<T,KS,RPS,0>((device const uchar*)sd_w,sd_s,sd_b,v6,(device const uchar*)sd_w,sd_s,sd_b,v6,x+v10,thread_index_in_simdgroup,result);
    } else {
        auto v14 = (v5 * 8u);
        auto v13 = (v14 + simdgroup_index_in_threadgroup);
        auto v12 = rhs[v13];
        auto v16 = (v12 * 2048u);
        auto v15 = (v16 + v6);
        auto v18 = (simdgroup_index_in_threadgroup * 512u);
        auto v17 = (v7 + v18);
        rd::qmv_rows<T,K,RPS,0>((device const uchar*)w,scales,biases,v15,(device const uchar*)w,scales,biases,v15,x+v17,thread_index_in_simdgroup,result);
    }
    auto v20 = (thread_index_in_simdgroup == 0u);
    if (v20) {
        auto v21 = 0u;
        while (true) {
            auto v22 = (v21 < uint(RPS));
            if (v22) {
                auto v24 = (simdgroup_index_in_threadgroup * uint(RPS));
                auto v23 = (v24 + v21);
                auto v25 = result[v21];
                part[v23]=half(v25);
                v21 = (v21 + 1u);
            } else {
                break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v28 = (simdgroup_index_in_threadgroup == 0u);
    if (v28) {
        auto v29 = (thread_index_in_simdgroup < uint(RPS));
        if (v29) {
            auto v30 = as_type<float>(0u);
            auto v31 = 0u;
            while (true) {
                auto v34 = (v31 < 8u);
                if (v34) {
                    auto v39 = (v31 * uint(RPS));
                    auto v38 = (v39 + thread_index_in_simdgroup);
                    auto v37 = float(part[v38]);
                    auto v42 = (v5 * 8u);
                    auto v41 = (v42 + v31);
                    auto v40 = float(scores[v41]);
                    auto v36 = (v37 * v40);
                    auto v35 = float(half(v36));
                    auto v44 = (v35 + v30);
                    auto v43 = float(half(v44));
                    v30 = v43;
                    v31 = (v31 + 1u);
                } else {
                    break;
                }
            }
            auto v46 = (v7 + 4608u);
            auto v45 = float(x[v46]);
            auto v32 = float(gabbro_mlx_sigmoid(half(v45)));
            auto v50 = (8u * uint(RPS));
            auto v49 = (v50 + thread_index_in_simdgroup);
            auto v48 = float(part[v49]);
            auto v47 = (v32 * v48);
            auto v33 = float(half(v47));
            auto v53 = (v5 * 2048u);
            auto v52 = (v53 + v6);
            auto v51 = (v52 + thread_index_in_simdgroup);
            auto v54 = (v30 + v33);
            y[v51] = half(v54);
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
                while (true) {
                    auto v22 = (v18 < 2048u);
                    if (v22) {
                        auto v26 = (v17 * 16u);
                        auto v27 = (v18 / 128u);
                        auto v23 = (v26 + v27);
                        auto v24 = 0u;
                        while (true) {
                            auto v28 = (v24 < 8u);
                            if (v28) {
                                auto v29 = v24;
                                auto v32 = (v17 * 2048u);
                                auto v31 = (v32 + v18);
                                auto v30 = (v31 + v24);
                                g[v29]=((device const uchar*)sg_w)[v30],u[v29]=((device const uchar*)su_w)[v30];
                                v24 = (v24 + 1u);
                            } else {
                                break;
                            }
                        }
                        auto v25 = 0u;
                        while (true) {
                            auto v34 = (v25 < uint(M));
                            if (v34) {
                                auto v35 = as_type<float>(0u);
                                auto v36 = as_type<float>(0u);
                                auto v37 = as_type<float>(0u);
                                v24 = 0u;
                                while (true) {
                                    auto v38 = (v24 < 8u);
                                    if (v38) {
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
                                        v24 = (v24 + 1u);
                                    } else {
                                        break;
                                    }
                                }
                                gate[v25]+=float(sg_s[v23])*v36+v35*float(sg_b[v23]);
                                up[v25]+=float(su_s[v23])*v37+v35*float(su_b[v23]);
                                v25 = (v25 + 1u);
                            } else {
                                break;
                            }
                        }
                        v18 = (v18 + 256u);
                    } else {
                        break;
                    }
                }
                auto v19 = 0u;
                while (true) {
                    auto v49 = (v19 < uint(M));
                    if (v49) {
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
                        v19 = (v19 + 1u);
                    } else {
                        break;
                    }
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
            gt::qmv_rows<T,K,1,0>((device const uchar*)g_w,g_s,g_b,0,(device const uchar*)g_w,g_s,g_b,0,x+v6,thread_index_in_simdgroup,result);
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
        st::qmv_rows<T,K,RPS,RPS>((device const uchar*)sg_w,sg_s,sg_b,v69,(device const uchar*)su_w,su_s,su_b,v69,x+v6,thread_index_in_simdgroup,result);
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
            rt::qmv_rows<T,K,1,1>((device const uchar*)w,scales,biases,v103,(device const uchar*)w,scales,biases,v103+NI,x+v6,thread_index_in_simdgroup,pair,x+v105);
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
    rt::qmv_rows<T,K,RPS,RPS>((device const uchar*)w,scales,biases,v121,(device const uchar*)w,scales,biases,v121+NI,x+v6,thread_index_in_simdgroup,result);
    auto v126 = (v9 * 512u);
    auto v125 = (v7 + v126);
    auto v124 = (v125 + v10);
    swiglu_store<T,RPS>(result,y+v124,thread_index_in_simdgroup);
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
    project<BITS,64,false,half,K,4,0,float>(w,scales,biases,v14,w,scales,biases,0,x+v17,lane,acc);
    auto v19 = (lane == 0u);
    if (v19) {
        auto v20 = 0u;
        while (true) {
            auto v21 = (v20 < 4u);
            if (v21) {
                auto v24 = (tile.y * uint(N));
                auto v23 = (v24 + v7);
                auto v22 = (v23 + v20);
                auto v25 = acc[v20];
                y[v22] = half(v25);
                v20 = (v20 + 1u);
            } else {
                break;
            }
        }
    }
)msl";
// Generated from expert_swiglu.rt, SHA-256 19447f73237f98f5bde5de9b11a6cb0ae65c813abe1f5c4cdf4a5b87d4d59bc7
inline constexpr char expert_swiglu[] = R"msl(

    auto v0 = 0u;
    while (true) {
        auto v1 = (v0 < 4u);
        if (v1) {
            auto v2 = float(g[v0]);
            auto v5 = float(gabbro_mlx_sigmoid(half(v2)));
            auto v4 = (v2 * v5);
            auto v3 = float(half(v4));
            auto v6 = v0;
            auto v8 = float(u[v0]);
            auto v7 = (v3 * v8);
            result[v6]=half(v7);
            v0 = (v0 + 1u);
        } else {
            break;
        }
    }
)msl";
// Generated from gdn_projection.rt, SHA-256 70380db53db9b2b137fff1bcd63bfb43812359f4e8506d409b92938b330d28ff
inline constexpr char gdn_projection[] = R"msl(
float acc[4]={}, v[8];
    auto v7 = (group * 2u);
    auto v6 = (v7 + simd);
    auto v3 = (v6 * 4u);
    auto v4 = (lane * 8u);
    while (true) {
        auto v8 = (v4 < 2048u);
        if (v8) {
            auto v9 = hc_load_vector<half,8,8>(x+v4,v);
            auto v10 = 0u;
            while (true) {
                auto v11 = (v10 < 4u);
                if (v11) {
                    auto v12 = (v3 + v10);
                    auto v14 = (v12 * 32u);
                    auto v15 = (v4 / 64u);
                    auto v13 = (v14 + v15);
                    auto v16 = v10;
                    auto v18 = (v12 * 2048u);
                    auto v17 = (v18 + v4);
                    acc[v16]+=hc_qdot<8,8>(weights+v17,v,scales[v13],biases[v13],v9);
                    v10 = (v10 + 1u);
                } else {
                    break;
                }
            }
            v4 = (v4 + 256u);
        } else {
            break;
        }
    }
    auto v5 = 0u;
    while (true) {
        auto v20 = (v5 < 4u);
        if (v20) {
            auto v22 = acc[v5];
            auto v21 = simd_sum(v22);
            auto v23 = (lane == 0u);
            if (v23) {
                auto v24 = (v3 + v5);
                auto v25 = (v24 < 8192u);
                if (v25) {
                    qkv[v24]=half(v21);
                } else {
                    auto v27 = (v24 < 12288u);
                    if (v27) {
                        auto v28 = (v24 - 8192u);
                        z[v28]=half(v21);
                    } else {
                        auto v30 = (v24 < 12320u);
                        if (v30) {
                            auto v31 = (v24 - 12288u);
                            a[v31]=half(v21);
                        } else {
                            auto v33 = (v24 - 12320u);
                            b[v33]=half(v21);
                        }
                    }
                }
            }
            v5 = (v5 + 1u);
        } else {
            break;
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
    while (true) {
        auto v41 = (v14 < 8u);
        if (v41) {
            auto v44 = (v13 * 256u);
            auto v45 = (tid.x * 8u);
            auto v43 = (v44 + v45);
            auto v42 = (v43 + v14);
            partial[v42]=half(acc.values[v14]);
            v14 = (v14 + 1u);
        } else {
            break;
        }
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
        while (true) {
            auto v27 = (v26 < d.parts);
            if (v27) {
                auto v29 = v25;
                auto v31 = (v24 + v26);
                auto v30 = stats[v31].x;
                auto v28 = max(v29,v30);
                v25 = v28;
                v26 = (v26 + 32u);
            } else {
                break;
            }
        }
        auto v32 = simd_max(v25);
        v25 = v32;
        v26 = 0u;
        while (true) {
            auto v33 = (v26 < d.parts);
            if (v33) {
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
                    while (true) {
                        auto v52 = (v49 < 8u);
                        if (v52) {
                            auto v56 = (v35 * 256u);
                            auto v57 = (lane * 8u);
                            auto v55 = (v56 + v57);
                            auto v54 = (v55 + v49);
                            auto v53 = float(partial[v54]);
                            auto v58 = v49;
                            auto v60 = acc.values[v49];
                            auto v59 = metal::fma(v48, v53, v60);
                            acc.values[v58]=v59;
                            v49 = (v49 + 1u);
                        } else {
                            break;
                        }
                    }
                }
                v26 = (v26 + 32u);
            } else {
                break;
            }
        }
        auto v62 = simd_sum(v9);
        v9 = v62;
    }
    auto v10 = 0u;
    while (true) {
        auto v63 = (v10 < 8u);
        if (v63) {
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
            v10 = (v10 + 1u);
        } else {
            break;
        }
    }
)msl";
// Generated from gqa_scan.rt, SHA-256 56730a10f498a1b505dd6965da3b3f7ed11baae5875c806bb4c11570eef3c553
inline constexpr char gqa_scan[] = R"msl(
float q[8];
    auto v9 = (row % d.rows);
    auto v13 = (start + v9);
    auto v10 = (v13 + 1u);
    auto v11 = 0u;
    while (true) {
        auto v14 = (v11 < 8u);
        if (v14) {
            auto v15 = v11;
            auto v20 = (row * 256u);
            auto v21 = (lane * 8u);
            auto v19 = (v20 + v21);
            auto v18 = (v19 + v11);
            auto v17 = float(query[v18]);
            auto v16 = (v17 * as_type<float>(1031798784u));
            q[v15]=v16;
            v11 = (v11 + 1u);
        } else {
            break;
        }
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
    while (true) {
        auto v44 = (v12 < v10);
        if (v44) {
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
        } else {
            break;
        }
    }
)msl";
// Generated from gqa_visit.rt, SHA-256 da33d74698423a5cff0807a22d76ad48094d0b6a21e4beffd1dc17d429addbc3
inline constexpr char gqa_visit[] = R"msl(

    auto v4 = as_type<float>(0u);
    auto v5 = 0u;
    while (true) {
        auto v10 = (v5 < 8u);
        if (v10) {
            auto v12 = q[v5];
            auto v14 = (t * d.ks);
            auto v16 = (lane * 8u);
            auto v15 = (v16 + v5);
            auto v13 = float(kv_read(k+v14,v15));
            auto v11 = metal::fma(v12, v13, v4);
            v4 = v11;
            v5 = (v5 + 1u);
        } else {
            break;
        }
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
    while (true) {
        auto v24 = (v5 < 8u);
        if (v24) {
            auto v26 = (t * d.vs);
            auto v28 = (lane * 8u);
            auto v27 = (v28 + v5);
            auto v25 = float(kv_read(v+v26,v27));
            auto v29 = v5;
            auto v31 = values[v5];
            auto v32 = (v9 * v25);
            auto v30 = metal::fma(v31, v8, v32);
            values[v29]=v30;
            v5 = (v5 + 1u);
        } else {
            break;
        }
    }
)msl";
// Generated from mix_experts.rt, SHA-256 e66049e224eae42e48787d0fc826c8ec626ba598c0a911a3086ad4517058a84a
inline constexpr char mix_experts[] = R"msl(

    auto v4 = (i / 512u);
    auto v3 = float(gate[v4]);
    auto v1 = float(gabbro_mlx_sigmoid(half(v3)));
    auto v2 = 0u;
    while (true) {
        auto v5 = (v2 < 4u);
        if (v5) {
            auto v8 = float(shared[i][v2]);
            auto v7 = (v1 * v8);
            auto v6 = float(half(v7));
            auto v9 = v2;
            auto v11 = float(routed[i][v2]);
            auto v10 = (v11 + v6);
            result[i][v9]=half(v10);
            v2 = (v2 + 1u);
        } else {
            break;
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
            while (true) {
                auto v23 = (v22 < 2u);
                if (v23) {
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
                    v22 = (v22 + 1u);
                } else {
                    break;
                }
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
            while (true) {
                auto v49 = (v48 < 2u);
                if (v49) {
                    auto v50 = as_type<float>(0u);
                    auto v51 = 0u;
                    while (true) {
                        auto v52 = (v51 < 16u);
                        if (v52) {
                            auto v53 = v50;
                            auto v56 = (v51 * 32u);
                            auto v55 = (v56 + lane);
                            auto v54 = partials[v55][v48];
                            v50 = (v53 + v54);
                            v51 = (v51 + 1u);
                        } else {
                            break;
                        }
                    }
                    auto v60 = (v5 * 256u);
                    auto v61 = (tile.x * 8u);
                    auto v59 = (v60 + v61);
                    auto v58 = (v59 + v6);
                    auto v57 = (v58 + v48);
                    y[v57] = half(v50);
                    v48 = (v48 + 1u);
                } else {
                    break;
                }
            }
        }
    }
)msl";
// Generated from route_blocks.rt, SHA-256 5fb68b894003efcfb272d9ba283e7df8b9f62a6b6cf3c413ccec9f46407ec836
inline constexpr char route_blocks[] = R"msl(
threadgroup atomic_int local_count;
    auto v5 = (expert == 0u);
    if (v5) {
        atomic_store_explicit(&local_count,0,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v2 = 0u;
    auto v3 = uint(M);
    while (true) {
        auto v8 = (v2 < v3);
        if (v8) {
            auto v10 = (v2 + v3);
            auto v9 = (v10 / 2u);
            auto v12 = indices[v9];
            auto v11 = (v12 < expert);
            if (v11) {
                v2 = (v9 + 1u);
            } else {
                v3 = v9;
            }
        } else {
            break;
        }
    }
    auto v4 = v2;
    v3 = uint(M);
    while (true) {
        auto v13 = (v2 < v3);
        if (v13) {
            auto v15 = (v2 + v3);
            auto v14 = (v15 / 2u);
            auto v17 = indices[v14];
            auto v16 = (v17 <= expert);
            if (v16) {
                v2 = (v14 + 1u);
            } else {
                v3 = v14;
            }
        } else {
            break;
        }
    }
    while (true) {
        auto v18 = (v4 < v2);
        if (v18) {
            auto v21 = uint(atomic_fetch_add_explicit(&local_count,1,memory_order_relaxed));
            auto v19 = (v21 * 3u);
            auto v20 = (v2 - v4);
            auto v22 = (v20 > 32u);
            if (v22) {
                v20 = 32u;
            }
            block_meta[v19]=int(v4);
            auto v24 = (v19 + 1u);
            block_meta[v24]=int(expert);
            auto v26 = (v19 + 2u);
            block_meta[v26]=int(v20);
            v4 = (v4 + 32u);
        } else {
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v29 = (expert == 0u);
    if (v29) {
        block_count[0]=atomic_load_explicit(&local_count,memory_order_relaxed);
    }
)msl";
// Generated from route_permutation.rt, SHA-256 0cb44aa3c0b72226dea8c631ed1887eccea864a43b0e063e92f42c0e0aba7a3c
inline constexpr char route_permutation[] = R"msl(
threadgroup atomic_uint cursor[256];
threadgroup uint totals[8];
    atomic_store_explicit(&cursor[e],0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v2 = e;
    while (true) {
        auto v7 = (v2 < uint(count));
        if (v7) {
            auto v9 = ids[v2];
            auto v8 = atomic_fetch_add_explicit(&cursor[v9],1u,memory_order_relaxed);
            v2 = (v2 + 256u);
        } else {
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v3 = atomic_load_explicit(&cursor[e],memory_order_relaxed);
    auto v4 = simd_prefix_exclusive_sum(v3);
    auto v12 = (e % 32u);
    auto v11 = (v12 == 31u);
    if (v11) {
        auto v13 = (e / 32u);
        auto v14 = (v4 + v3);
        totals[v13]=v14;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v2 = 0u;
    while (true) {
        auto v18 = v2;
        auto v19 = (e / 32u);
        auto v17 = (v18 < v19);
        if (v17) {
            auto v20 = v4;
            auto v21 = totals[v2];
            v4 = (v20 + v21);
            v2 = (v2 + 1u);
        } else {
            break;
        }
    }
    atomic_store_explicit(&cursor[e],v4,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v2 = e;
    while (true) {
        auto v24 = (v2 < uint(count));
        if (v24) {
            auto v25 = ids[v2];
            auto v26 = atomic_fetch_add_explicit(&cursor[v25],1u,memory_order_relaxed);
            experts[v26]=v25;
            auto v28 = (v2 / 8u);
            tokens[v26]=v28;
            inverse[v2]=v26;
            v2 = (v2 + 256u);
        } else {
            break;
        }
    }
)msl";
// Generated from router_gemv.rt, SHA-256 a63f55af3b4140ae51c5bb512e480dfe6b791f0e64a2dc459071b46d2ba1393e
inline constexpr char router_gemv[] = R"msl(
float acc[4]={};
    auto v7 = (group.x * 16u);
    auto v8 = (simd * 4u);
    auto v4 = (v7 + v8);
    auto v5 = (lane * 4u);
    while (true) {
        auto v9 = (v5 < 2048u);
        if (v9) {
            auto v10 = 0u;
            while (true) {
                auto v11 = (v10 < 4u);
                if (v11) {
                    auto v16 = (group.y * 2048u);
                    auto v15 = (v16 + v5);
                    auto v14 = (v15 + v10);
                    auto v12 = float(x[v14]);
                    auto v13 = 0u;
                    while (true) {
                        auto v17 = (v13 < 4u);
                        if (v17) {
                            auto v22 = (v4 + v13);
                            auto v21 = (v22 * 2048u);
                            auto v20 = (v21 + v5);
                            auto v19 = (v20 + v10);
                            auto v18 = float(weights[v19]);
                            auto v23 = v13;
                            auto v25 = acc[v13];
                            auto v24 = metal::fma(v12, v18, v25);
                            acc[v23]=v24;
                            v13 = (v13 + 1u);
                        } else {
                            break;
                        }
                    }
                    v10 = (v10 + 1u);
                } else {
                    break;
                }
            }
            v5 = (v5 + 128u);
        } else {
            break;
        }
    }
    auto v6 = 0u;
    while (true) {
        auto v27 = (v6 < 4u);
        if (v27) {
            auto v28 = acc[v6];
            auto v29 = 16u;
            while (true) {
                auto v30 = (v29 > 0u);
                if (v30) {
                    auto v31 = v28;
                    auto v32 = simd_shuffle_down(v28,v29);
                    v28 = (v31 + v32);
                    v29 = (v29 / 2u);
                } else {
                    break;
                }
            }
            auto v33 = (lane == 0u);
            if (v33) {
                auto v36 = (group.y * 256u);
                auto v35 = (v36 + v4);
                auto v34 = (v35 + v6);
                y[v34] = half(v28);
            }
            v6 = (v6 + 1u);
        } else {
            break;
        }
    }
)msl";
}
