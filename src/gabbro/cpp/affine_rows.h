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
#ifdef HC_PAIR
inline void store_pair(device half* activated,device half* injection,uint i,float v){
    uint row=i/260,col=i%260;
    if(col<256) activated[row*256+col]=hc_epilogue(half(v));
    else injection[row*4+col-256]=half(v);
}
#endif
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
    constexpr int pack=hc_pack_factor<BITS>();
    constexpr int width=(BITS==2 || INPUTS%(64*pack)?1:2)*pack;
#ifdef HC_PAIR
#define store_projection(i,v) store_pair(logits,injection,i,v)
#elif defined(HC_ACTIVATE)
#define store_projection(i,v) logits[i]=hc_epilogue(half(v))
#else
#define store_projection(i,v) logits[i]=half(v)
#endif
)msl"+rattle::affine_projection+R"msl(
#undef store_projection
#undef select_row
}
)msl";
}

struct AffineLayout {
    int tile,columns;
    size_t groups,rows;
};
inline AffineLayout affine_layout(int inputs,int outputs,int bits,int group,int n){
    auto schedule=[](int tile,int cols,size_t groups,size_t rows){return AffineLayout{tile,cols,groups,rows};};
#include "rattle/affine_layout.inc"
}

enum class AffineStore { Plain, Activate, Pair };
inline Dispatch affine_dispatch(int inputs,int outputs,int bits,int group,int n,vector<Binding> bindings,
                                AffineStore store=AffineStore::Plain){
    auto [tile,columns,groups,rows]=affine_layout(inputs,outputs,bits,group,n);
    static thread_local map<array<int,6>,NS::SharedPtr<MTL::ComputePipelineState>> kernels;
    auto& kernel=kernels[{inputs,outputs,bits,group,tile,int(store)}];
    if(!kernel){
        string header="#include <metal_stdlib>\n";
        if(store!=AffineStore::Plain){
            header+=program::activation;
            header+=store==AffineStore::Pair?"#define HC_PAIR\n":"#define HC_ACTIVATE\n";
        }
        Library lib(header+hc::projection_math+affine_source(inputs,outputs,bits,group,tile,columns));
        kernel=lib.pipeline("affine_rows");
    }
    return {kernel,{groups,rows,1},{64,1,1},std::move(bindings)};
}

inline A affine_rows(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits,bool activate=false){
    int inputs=x.shape(-1),outputs=packed.shape(0),n=x.size()/inputs;
    static thread_local map<array<int,5>,array<shared_ptr<Plan>,13>> projections;
    auto& plans=projections[{inputs,outputs,bits,group,activate}];
    shared_ptr<Plan> prompt;
    auto& plan=n>13?prompt:plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
            affine_dispatch(inputs,outputs,bits,group,n,{in(0),in(1),in(2),in(3),out(0)},
                            activate?AffineStore::Activate:AffineStore::Plain)
        },initializer_list<size_t>{});
    auto shape=x.shape();
    shape.back()=outputs;
    return A(shape,gbr::float16,plan,{x,packed,scales,biases});
}
}
