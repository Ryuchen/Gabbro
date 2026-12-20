#pragma once
#include "rattle/decode.h"
#include "metal_plan.h"
namespace native {

// Short causal queries share K and V across four adjacent query heads.
// Bind the evaluated cache strides, including slices of larger KV pages.
struct SplitPrompt final:gbr::Primitive {
    SplitPrompt():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "SplitPrompt";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Split attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        int n=x[0].shape(2),len=x[1].shape(2);
        struct SplitLayout {int tile,span,parts;};
        auto layout=[&]{
            auto split_schedule=[](int tile,int span,int parts){return SplitLayout{tile,span,parts};};
#include "rattle/split_layout.inc"
        };
        auto [tile,span,parts]=layout();
        static thread_local map<int,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
        auto& split=pipelines[tile];
        auto& merge=pipelines[0];
        if(!split){
            Library lib("#define BLOCK "+to_string(tile)+"\n"+R"msl(
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        struct Dims {uint n,len,span,parts,kh,ks,vh,vs;};
        kernel void split_qkv(device const half* q,device const half* k,device const half* v,
            constant Dims& d,device float* partials,device float2* stats,
            uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint warp [[simdgroup_index_in_threadgroup]]){
        )msl"+string(rattle::split_qkv)+R"msl(
        }
        kernel void merge_qkv(device const float* partials,device const float2* stats,
            constant Dims& d,device half* out,uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]){
        )msl"+string(rattle::merge_qkv)+R"msl(
        })msl");
            split=lib.pipeline("split_qkv");
            if(!merge) merge=lib.pipeline("merge_qkv");
        }
        array<uint32_t,8> dims{uint32_t(n),uint32_t(len),uint32_t(span),uint32_t(parts),
            uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),
            uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
        constexpr size_t rows=16*8*40;
        auto scratch=Workspace::acquire(stream(),split->device(),rows*258*sizeof(float));
        auto& e=gbr::metal::get_command_encoder(stream());
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        e.set_compute_pipeline_state(split.get());
        for(int i=0;i<3;i++) e.set_input_array(x[i],i);
        e.set_bytes(dims,3);
        e.set_buffer(scratch.get(),4,0);
        e.set_buffer(scratch.get(),5,rows*256*sizeof(float));
        e.dispatch_threadgroups({size_t(parts),4,1},{256,1,1});
        e.barrier();
        e.set_compute_pipeline_state(merge.get());
        e.set_buffer(scratch.get(),0,0);
        e.set_buffer(scratch.get(),1,rows*256*sizeof(float));
        e.set_bytes(dims,2);
        e.set_output_array(y[0],3);
        e.dispatch_threadgroups({size_t(n)*16,1,1},{32,1,1});
        e.barrier();
    }
};
inline A split_prompt_attention(const A& q,const A& k,const A& v){
    static thread_local auto plan=make_shared<SplitPrompt>();
    return A(q.shape(),gbr::float16,plan,{gbr::contiguous(q),k,v});
}
}
