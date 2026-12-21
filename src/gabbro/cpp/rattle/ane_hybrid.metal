#include <metal_stdlib>
using namespace metal;

kernel void qwen35_ane_pack_input_tiled_float16_t(
    device const half* x [[buffer(0)]],device half* planar [[buffer(1)]],
    constant int& M [[buffer(2)]],constant int& K [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],uint2 tid [[thread_position_in_threadgroup]]){

threadgroup half tile[32][33];
    auto v6 = tid.y;
    for (; v6 < 32u; v6 += 8u) {
        auto v10 = (group.y * 32u);
        auto v8 = (v10 + v6);
        auto v11 = (group.x * 32u);
        auto v9 = (v11 + tid.x);
        auto v12 = (v8 < uint(M));
        if (v12) {
            auto v13 = (v9 < uint(K));
            if (v13) {
                auto v14 = v6;
                auto v16 = (v8 * uint(K));
                auto v15 = (v16 + v9);
                tile[v14][tid.x]=x[v15];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v6 = tid.y;
    for (; v6 < 32u; v6 += 8u) {
        auto v22 = (group.x * 32u);
        auto v20 = (v22 + v6);
        auto v23 = (group.y * 32u);
        auto v21 = (v23 + tid.x);
        auto v24 = (v20 < uint(K));
        if (v24) {
            auto v25 = (v21 < uint(M));
            if (v25) {
                auto v27 = (v20 * uint(M));
                auto v26 = (v27 + v21);
                planar[v26]=tile[tid.x][v6];
            }
        }
    }

}

kernel void mtp_pack_scaled(device const half* input,device half* output,device const float* scale,constant uint4& shape,
    uint2 tid [[thread_position_in_threadgroup]],uint2 group [[threadgroup_position_in_grid]]){
    constexpr uint pack=1;

threadgroup half tile[16][17];
    auto v13 = (group.x * 16u);
    auto v8 = (v13 + tid.x);
    auto v14 = (group.y * 16u);
    auto v9 = (v14 + tid.y);
    auto v10 = as_type<float>(0u);
    auto v15 = (pack == 1u);
    if (v15) {
        auto v16 = (v9 < shape.x);
        if (v16) {
            auto v19 = (v9 * shape.y);
            auto v18 = (v19 + v8);
            auto v17 = float(input[v18]);
            auto v20 = scale[v9];
            v10 = (v17 * v20);
        }
    } else {
        auto v23 = (v9 * shape.z);
        auto v22 = (v23 + v8);
        auto v21 = float(input[v22]);
        v10 = v21;
    }
    tile[tid.y][tid.x]=half(v10);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v26 = (group.x * 16u);
    auto v11 = (v26 + tid.y);
    auto v27 = (group.y * 16u);
    auto v12 = (v27 + tid.x);
    auto v28 = (pack == 1u);
    if (v28) {
        auto v30 = (v11 * shape.z);
        auto v29 = (v30 + v12);
        auto v31 = float(tile[tid.x][tid.y]);
        output[v29]=half(v31);
    } else {
        auto v33 = (v11 < shape.x);
        if (v33) {
            auto v35 = (v11 * shape.y);
            auto v34 = (v35 + v12);
            auto v37 = float(tile[tid.x][tid.y]);
            auto v38 = scale[v11];
            auto v36 = (v37 / v38);
            output[v34]=half(v36);
        }
    }

}

kernel void mtp_unpack_scaled(device const half* input,device half* output,device const float* scale,constant uint4& shape,
    uint2 tid [[thread_position_in_threadgroup]],uint2 group [[threadgroup_position_in_grid]]){
    constexpr uint pack=0;

threadgroup half tile[16][17];
    auto v13 = (group.x * 16u);
    auto v8 = (v13 + tid.x);
    auto v14 = (group.y * 16u);
    auto v9 = (v14 + tid.y);
    auto v10 = as_type<float>(0u);
    auto v15 = (pack == 1u);
    if (v15) {
        auto v16 = (v9 < shape.x);
        if (v16) {
            auto v19 = (v9 * shape.y);
            auto v18 = (v19 + v8);
            auto v17 = float(input[v18]);
            auto v20 = scale[v9];
            v10 = (v17 * v20);
        }
    } else {
        auto v23 = (v9 * shape.z);
        auto v22 = (v23 + v8);
        auto v21 = float(input[v22]);
        v10 = v21;
    }
    tile[tid.y][tid.x]=half(v10);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto v26 = (group.x * 16u);
    auto v11 = (v26 + tid.y);
    auto v27 = (group.y * 16u);
    auto v12 = (v27 + tid.x);
    auto v28 = (pack == 1u);
    if (v28) {
        auto v30 = (v11 * shape.z);
        auto v29 = (v30 + v12);
        auto v31 = float(tile[tid.x][tid.y]);
        output[v29]=half(v31);
    } else {
        auto v33 = (v11 < shape.x);
        if (v33) {
            auto v35 = (v11 * shape.y);
            auto v34 = (v35 + v12);
            auto v37 = float(tile[tid.x][tid.y]);
            auto v38 = scale[v11];
            auto v36 = (v37 / v38);
            output[v34]=half(v36);
        }
    }

}
