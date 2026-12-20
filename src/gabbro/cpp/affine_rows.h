// SPDX-License-Identifier: Apache-2.0
// Projection arithmetic adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
#pragma once
#include "rattle/decode.h"
#include "metal_plan.h"

namespace hc {
inline const string projection_math=R"msl(
using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {
    return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits);
}

template <int bits>
inline constexpr short hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
}

template <typename T, int N, int bits>
inline float hc_load_vector(const device T* x, thread float* xt) {
)msl"+string(rattle::affine_load)+R"msl(
}

template <int N, int bits>
inline float hc_qdot(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
)msl"+rattle::affine_dot+R"msl(
}

template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
)msl"+rattle::affine_load+R"msl(
}
)msl";
}

namespace native {
inline string affine_source(int inputs,int outputs,int bits,int group_size=64,int tile=1,int columns=4){
    return "constant constexpr int INPUTS="+to_string(inputs)+",OUTPUTS="+to_string(outputs)+
           ",GS="+to_string(group_size)+",BITS="+to_string(bits)+",TILE="+to_string(tile)+
           ",columns="+to_string(columns)+R"msl(;
kernel void affine_rows(device const half* x,device const uchar* weights,
                     device const half* scales,device const half* biases,
                     device half* logits,
#ifdef DRAFT_ROWS
                     device const int* selection,
#endif
                     uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    constexpr int pack=hc_pack_factor<BITS>();
    constexpr int width=(BITS==2 || INPUTS%(64*pack)?1:2)*pack;
)msl"+rattle::affine_projection+R"msl(
#undef select_row
}
)msl";
}

inline Dispatch affine_dispatch(int inputs,int outputs,int bits,int group,int n,vector<Binding> bindings){
    // Shared blocks retain each row's single-token reduction order.
    bool wide=inputs>=2048 && outputs>=2048 && group==64 && (bits==5 || bits==6 || bits==8);
    int tile=wide && n<=4?n:1;
    int columns=tile>1?2:4;
    static thread_local map<array<int,5>,NS::SharedPtr<MTL::ComputePipelineState>> kernels;
    auto& kernel=kernels[{inputs,outputs,bits,group,tile}];
    if(!kernel){
        Library lib("#include <metal_stdlib>\n"+hc::projection_math+affine_source(inputs,outputs,bits,group,tile,columns));
        kernel=lib.pipeline("affine_rows");
    }
    size_t groups=(outputs+2*columns-1)/(2*columns);
    return {kernel,{groups,size_t(n/tile),1},{64,1,1},std::move(bindings)};
}

inline A affine_rows(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits){
    int inputs=x.shape(-1),outputs=packed.shape(0),n=x.size()/inputs;
    static thread_local map<array<int,4>,array<shared_ptr<Plan>,13>> projections;
    auto& plans=projections[{inputs,outputs,bits,group}];
    shared_ptr<Plan> prompt;
    auto& plan=n>13?prompt:plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
            affine_dispatch(inputs,outputs,bits,group,n,{in(0),in(1),in(2),in(3),out(0)})
        },initializer_list<size_t>{});
    auto shape=x.shape();
    shape.back()=outputs;
    return A(shape,gbr::float16,plan,{x,packed,scales,biases});
}
}
