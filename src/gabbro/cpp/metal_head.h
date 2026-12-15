#pragma once
#include "hc_decode.h"
#include <Metal/Metal.hpp>

namespace native {
inline const string head_source="#include <metal_stdlib>\n"+hc::projection_math+R"msl(
kernel void project6(device const half* x,device const uchar* weights,
                     device const half* scales,device const half* biases,
                     device half* logits,uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    uint base=group.x*8+simd*4;
    float acc[4]={};
    for(uint k=lane*8;k<2048;k+=256){
        float v[8];
        float sum=hc_load_vector<half,8,6>(x+group.y*2048+k,v);
        for(uint i=0;i<4;i++){
            uint g=(base+i)*32+k/64;
            acc[i]+=hc_qdot<8,6>(weights+(base+i)*1536+k*3/4,v,scales[g],biases[g],sum);
        }
    }
    for(uint i=0;i<4;i++){
        float value=simd_sum(acc[i]);
        if(!lane) logits[group.y*248320+base+i]=half(value);
    }
}
kernel void top_token(device const half* logits,device uint* ids,
                      uint3 group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    threadgroup float values[32];
    threadgroup uint indices[32];
    float best=-INFINITY;
    uint id=0;
    for(uint i=t;i<248320;i+=1024){
        float value=logits[group.x*248320+i];
        if(value>best){ best=value; id=i; }
    }
    float high=simd_max(best);
    uint first=simd_min(best==high?id:UINT_MAX);
    if(!lane){ values[simd]=high; indices[simd]=first; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!simd){
        high=simd_max(values[lane]);
        first=simd_min(values[lane]==high?indices[lane]:UINT_MAX);
        if(!lane) ids[group.x]=first;
    }
}
)msl";

struct Head {
    NS::SharedPtr<MTL::Device> device=NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    NS::SharedPtr<MTL::CommandQueue> queue=NS::TransferPtr(device->newCommandQueue());
    NS::SharedPtr<MTL::ComputePipelineState> project,top;
    NS::SharedPtr<MTL::Buffer> logits,ids;
    Head(){
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        NS::Error* error=nullptr;
        auto src=NS::String::string(head_source.c_str(),NS::UTF8StringEncoding);
        auto options=NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        // Fast math reassociates the affine dot product before FP16 rounding.
        options->setMathMode(MTL::MathModeSafe);
        auto library=NS::TransferPtr(device->newLibrary(src,options.get(),&error));
        if(!library) throw runtime_error(error->localizedDescription()->utf8String());
        auto pipeline=[&](const char* name){
            auto fn=NS::TransferPtr(library->newFunction(NS::String::string(name,NS::UTF8StringEncoding)));
            auto state=NS::TransferPtr(device->newComputePipelineState(fn.get(),&error));
            if(!state) throw runtime_error(error->localizedDescription()->utf8String());
            return state;
        };
        project=pipeline("project6");
        top=pipeline("top_token");
        logits=NS::TransferPtr(device->newBuffer(4*248320*2,MTL::ResourceStorageModeShared));
        ids=NS::TransferPtr(device->newBuffer(4*4,MTL::ResourceStorageModeShared));
        if(!queue || !logits || !ids) throw runtime_error("Metal head allocation failed");
    }
    const uint32_t* run(const Weights& w,const A& x){
        const auto& prefix=w.head;
        auto n=x.shape(0);
        if(n<1 || n>4 || x.shape()!=mx::Shape{n,2048} || x.dtype()!=mx::float16 ||
           !x.flags().row_contiguous || w.formats.at(prefix)!=pair{64,6} ||
           w.at(prefix+".weight").shape()!=mx::Shape{248320,384} ||
           w.at(prefix+".weight").dtype()!=mx::uint32 ||
           w.at(prefix+".scales").shape()!=mx::Shape{248320,32} ||
           w.at(prefix+".biases").shape()!=mx::Shape{248320,32} ||
           w.at(prefix+".scales").dtype()!=mx::float16 || w.at(prefix+".biases").dtype()!=mx::float16)
            throw invalid_argument("Unexpected target head layout");
        mx::eval(x);
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto cmd=queue->commandBuffer();
        auto enc=cmd->computeCommandEncoder();
        enc->setComputePipelineState(project.get());
        auto bind=[&](int i,const A& a){
            enc->setBuffer(static_cast<MTL::Buffer*>(a.buffer().ptr()),a.offset(),i);
        };
        bind(0,x);
        bind(1,w.at(prefix+".weight"));
        bind(2,w.at(prefix+".scales"));
        bind(3,w.at(prefix+".biases"));
        enc->setBuffer(logits.get(),0,4);
        enc->dispatchThreadgroups(MTL::Size(248320/8,n,1),MTL::Size(64,1,1));
        enc->setComputePipelineState(top.get());
        enc->setBuffer(logits.get(),0,0);
        enc->setBuffer(ids.get(),0,1);
        enc->dispatchThreadgroups(MTL::Size(n,1,1),MTL::Size(1024,1,1));
        enc->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();
        if(cmd->error()) throw runtime_error(cmd->error()->localizedDescription()->utf8String());
        return static_cast<const uint32_t*>(ids->contents());
    }
};
}
