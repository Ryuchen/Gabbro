#pragma once
#include "rattle/decode.h"
#include "select_eight.h"
#include "weights.h"
#include "metal_plan.h"

// Adapted from oMLX qwen35_moe_routed_decode and the local D30 vec/prevec kernels.
// Keep the two contributions to each split 3-bit field in the original order.
namespace verify {
// Adapted from oMLX qwen35_moe_router.py. Match MLX's two 128-value
// reductions before ranking the rounded FP16 probabilities by value and ID.
inline pair<A,A> route(const A& logits){
    static auto kernel=native::Library(select_eight_source).pipeline("select_eight");
    int n=logits.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {kernel,{1,size_t(n),1},{32,1,1},{native::in(0),native::out(0),native::out(1)}}
    },initializer_list<size_t>{});
    auto result=A::make_arrays({{n,8},{n,8}},{gbr::uint32,gbr::float16},plan,{gbr::contiguous(logits)});
    return {result[0],result[1]};
}

inline const string header=native::expert_sigmoid+R"msl(
// swiglu(gate, up) of the compiled mlx-vlm activation: both rounded to T,
// silu(gate) = gate * sigmoid(gate), then times up, each op in T.
template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    for (int row = 0; row < RPS; row++) {
      T g = static_cast<T>(result[row]);
      T u = static_cast<T>(result[row + RPS]);
      T t = g * gabbro_mlx_sigmoid<T>(g);
      yp[row] = t * u;
    }
  }
}

)msl"+native::expert_dot;
inline vector<A> expert_inputs(const Weights& weights,const string& p,const A& x){
    vector<A> args{x};
    for(auto prefix:{"switch_mlp.gate_up","shared_expert.gate_proj","shared_expert.up_proj",
                     "shared_expert_gate","switch_mlp.down_proj","shared_expert.down_proj"})
        for(auto suffix:{".weight",".scales",".biases"}) args.push_back(weights.at(p+prefix+suffix));
    return args;
}
inline int gate_blocks(int m,bool share){
    return m+(share?512/2:m*512/4)+m*8*512/4;
}
}

namespace native {
inline A router(const A& x,const A& weight){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=x.shape(0);
    auto& plan=plans.at(n-1);
    if(!plan){
        static auto kernel=Library(string()+R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void router_gemv(device const half* x,device const half* weights,device half* y,
            uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint simd [[simdgroup_index_in_threadgroup]]){
)msl"+rattle::router_gemv+R"msl(
        })msl").pipeline("router_gemv");
        plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{16,size_t(n),1},{128,1,1},{in(0),in(1),out(0)}}
        },initializer_list<size_t>{});
    }
    return A({n,256},gbr::float16,plan,{x,weight});
}


// M1 Max multirow routing folds contiguous K partitions in FP32.
// The single-row GEMV uses a different reduction tree.
inline A prompt_router(const A& x,const A& weight){
    int n=x.shape(0);
    unsigned rows=n;
    auto route_one=[&]{return router(x,weight);};
    auto route_tiles=[&](int parts){return tiled_gemm(x,weight,parts,16,0);};
    auto route_prompt=[&](size_t gx,size_t gy,size_t threads){
        static auto kernel=Library(string()+R"msl(
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        kernel void prompt_router(device const half* x,device const half* w,device const uint& n,
            device half* y,uint3 tile [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]],uint p [[simdgroup_index_in_threadgroup]]){
        )msl"+rattle::prompt_router+R"msl(
        })msl").pipeline("prompt_router");
        auto plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{gx,gy,1},{threads,1,1},{in(0),in(1),in(2),out(0)}}
        },initializer_list<size_t>{});
        return A({n,256},gbr::float16,plan,{gbr::contiguous(x),weight,A(n)});
    };
#include "rattle/router_layout.inc"
}

inline A experts(const Weights& w,const string& prefix,const A& x,const A& logits,
                 const optional<pair<A,A>>& residual=nullopt){
    int n=x.shape(0);
    int bits=w.formats.at(prefix+"switch_mlp.gate_up").second;
    static thread_local array<array<shared_ptr<Plan>,4>,2> plans[2];
    auto& plan=plans[bool(residual)].at(bits-3).at(n-1);
    if(!plan){
        Library lib("#include <metal_stdlib>\n"+verify::header+
            "#define INJECT "+to_string(bool(residual))+"\n#define BITS "+to_string(bits)+"\nconstant constexpr int M="+to_string(n)+R"msl(;
            using T=half;
            )msl"+select_eight_source+R"msl(
            kernel void expert_gate(device const half* x,device const uint* w,
                device const half* scales,device const half* biases,device const uint* rhs,
                device const uint* sg_w,device const half* sg_s,device const half* sg_b,
                device const uint* su_w,device const half* su_s,device const half* su_b,
                device const uint* g_w,device const half* g_s,device const half* g_b,device half* y,
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
                constexpr int K=2048,NI=512,RPS=2;
            )msl"+rattle::expert_gate+R"msl(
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
                constexpr int K=512,KS=512,NPART=9,RPS=M==1?2:4;
                #if !INJECT
                auto hidden=x;
                auto injection=x;
                #endif
            )msl"+rattle::expert_down+"}");
        vector<Binding> down{tmp(2),in(13),in(14),in(15),in(16),in(17),in(18),tmp(0),tmp(1),out(0)};
        if(residual) down.insert(down.end(),{in(20),in(21)});
        size_t rows=n,blocks=verify::gate_blocks(n,n>1);
        plan=make_shared<Plan>(vector<Dispatch>{
            {lib.pipeline("select_eight"),{1,rows,1},{32,1,1},{in(19),tmp(0),tmp(1)}},
            {lib.pipeline("expert_gate"),{1,blocks,1},{32,2,1},
                {in(0),in(1),in(2),in(3),tmp(0),in(4),in(5),in(6),in(7),in(8),in(9),in(10),in(11),in(12),tmp(2)}},
            {lib.pipeline("expert_down"),{1,2048*rows/(n==1?2:4),1},{32,9,1},
                std::move(down)}
        },initializer_list<size_t>{rows*8*4,rows*8*2,rows*4609*2});
    }
    auto inputs=verify::expert_inputs(w,prefix,x);
    inputs.push_back(logits);
    if(residual) inputs.insert(inputs.end(),{residual->first,residual->second});
    return A({n,residual?8192:2048},gbr::float16,plan,std::move(inputs));
}
}
