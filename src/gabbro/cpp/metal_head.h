#pragma once
#include "hc_decode.h"
#include <Metal/Metal.hpp>
#include <mlx/backend/metal/event.h>

namespace native {
inline const string head_source="#include <metal_stdlib>\n"+hc::projection_math+R"msl(
using T=half;
constant constexpr int K=8192,H=2048,R=256,HC=4,INJ=0,RPS=1,NO=32,TGS=320;
constant constexpr int GS_D=64,GS_I=64,GS_U=64,BITS_I=BITS_D;
kernel void final_down(device const half* x,device const half* w,
                       device const uint* down_w,device const half* down_s,device const half* down_b,
                       device half* xn,device float* parts,
                       uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                       uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
                       uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                       uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
    constexpr float eps=1e-6f;
    const device uint* inject_w=down_w;
    const device half* inject_s=down_s;
    const device half* inject_b=down_b;
)msl"+hc::norm_down+R"msl(
}
kernel void final_up(device const half* xn,device const float* parts,
                     device const uint* up_w,device const half* up_s,device const half* up_b,
                     device half* mixed,uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                     uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
    device half* inj=mixed;
)msl"+hc::up_mix+R"msl(
}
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
    NS::SharedPtr<MTL::ComputePipelineState> down,up,project,top;
    NS::SharedPtr<MTL::Buffer> normalized,partials,mixed,logits,ids;
    explicit Head(pair<int,int> bits){
        string source="#define BITS_D "+to_string(bits.first)+"\n#define BITS_U "+to_string(bits.second)+"\n"+head_source;
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        NS::Error* error=nullptr;
        auto src=NS::String::string(source.c_str(),NS::UTF8StringEncoding);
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
        down=pipeline("final_down");
        up=pipeline("final_up");
        project=pipeline("project6");
        top=pipeline("top_token");
        normalized=NS::TransferPtr(device->newBuffer(4*8192*2,MTL::ResourceStorageModePrivate));
        partials=NS::TransferPtr(device->newBuffer(4*4*260*4,MTL::ResourceStorageModePrivate));
        mixed=NS::TransferPtr(device->newBuffer(4*2048*2,MTL::ResourceStorageModePrivate));
        logits=NS::TransferPtr(device->newBuffer(4*248320*2,MTL::ResourceStorageModeShared));
        ids=NS::TransferPtr(device->newBuffer(4*4,MTL::ResourceStorageModeShared));
        if(!queue || !normalized || !partials || !mixed || !logits || !ids) throw runtime_error("Metal head allocation failed");
    }
    static Head& get(const Weights& w){
        const auto p=w.root+"hyper_connection_mixer.input_mix_weight_";
        auto bits=pair{w.formats.at(p+"down").second,w.formats.at(p+"up").second};
        static thread_local pair<int,int> layout{};
        static thread_local unique_ptr<Head> current;
        if(layout!=bits){
            current=make_unique<Head>(bits);
            layout=bits;
        }
        return *current;
    }
    vector<float> scores(int rows) const {
        auto values=static_cast<const __fp16*>(logits->contents());
        return vector<float>(values,values+rows*248320);
    }
    const uint32_t* run(const Weights& w,const A& x){
        const auto& prefix=w.head;
        auto n=x.shape(0);
        if(n<1 || n>4 || x.shape()!=mx::Shape{n,8192} || x.dtype()!=mx::float16 ||
           !x.flags().row_contiguous || w.formats.at(prefix)!=pair{64,6} ||
           w.at(prefix+".weight").shape()!=mx::Shape{248320,384} ||
           w.at(prefix+".weight").dtype()!=mx::uint32 ||
           w.at(prefix+".scales").shape()!=mx::Shape{248320,32} ||
           w.at(prefix+".biases").shape()!=mx::Shape{248320,32} ||
           w.at(prefix+".scales").dtype()!=mx::float16 || w.at(prefix+".biases").dtype()!=mx::float16)
            throw invalid_argument("Unexpected target head layout");
        mx::async_eval(x);
        auto ready=x.event();
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto cmd=queue->commandBuffer();
        if(ready.valid()) cmd->encodeWait(ready.cast<mx::metal::EventImpl>().mtl_event(),ready.value());
        auto enc=cmd->computeCommandEncoder();
        enc->setComputePipelineState(down.get());
        auto bind=[&](int i,const A& a){
            enc->setBuffer(static_cast<MTL::Buffer*>(a.buffer().ptr()),a.offset(),i);
        };
        auto hc=w.root+"hyper_connection_mixer.";
        auto affine=[&](const string& p){
            bind(2,w.at(p+".weight"));
            bind(3,w.at(p+".scales"));
            bind(4,w.at(p+".biases"));
        };
        bind(0,x);
        bind(1,w.at(hc+"hc_norm.weight"));
        affine(hc+"input_mix_weight_down");
        enc->setBuffer(normalized.get(),0,5);
        enc->setBuffer(partials.get(),0,6);
        enc->dispatchThreadgroups(MTL::Size(1,128,n),MTL::Size(256,1,1));
        enc->setComputePipelineState(up.get());
        enc->setBuffer(normalized.get(),0,0);
        enc->setBuffer(partials.get(),0,1);
        affine(hc+"input_mix_weight_up");
        enc->setBuffer(mixed.get(),0,5);
        enc->dispatchThreadgroups(MTL::Size(1,256,n),MTL::Size(320,1,1));
        enc->setComputePipelineState(project.get());
        enc->setBuffer(mixed.get(),0,0);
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
        // Surface producer errors after the consumer has completed.
        mx::eval(x);
        if(cmd->error()) throw runtime_error(cmd->error()->localizedDescription()->utf8String());
        return static_cast<const uint32_t*>(ids->contents());
    }
};
}
