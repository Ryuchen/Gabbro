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
        static thread_local map<int,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
        auto& merge=pipelines[0];
        auto& e=gbr::metal::get_command_encoder(stream());
        NS::SharedPtr<MTL::Buffer> scratch;
        array<uint32_t,8> dims;
        auto split_schedule=[&](int tile,unsigned span,unsigned parts,size_t bytes,size_t stats){
            auto& split=pipelines[tile];
            if(!split){
                Library lib(rattle::msl::split_attention(tile));
                split=lib.pipeline(rattle::msl::entry::split_qkv);
                if(!merge) merge=lib.pipeline(rattle::msl::entry::merge_qkv);
            }
            dims={uint32_t(n),uint32_t(len),span,parts,
                  uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),
                  uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
            scratch=Workspace::acquire(stream(),split->device(),bytes);
            y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
            program::split_prompt(e,split.get(),x[0],x[1],x[2],dims,scratch.get(),stats,parts);
        };
        auto synchronize=[&]{e.barrier();};
        auto merge_schedule=[&](size_t stats){
            program::merge_prompt(e,merge.get(),scratch.get(),stats,dims,y[0],n);
        };
#include "rattle/split_layout.inc"
    }
};
inline A split_prompt_attention(const A& q,const A& k,const A& v){
    static thread_local auto plan=make_shared<SplitPrompt>();
    return A(q.shape(),gbr::float16,plan,{gbr::contiguous(q),k,v});
}
}
