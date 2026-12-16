#pragma once
#include "base.h"
#include <map>
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>

namespace native {
struct Library {
    NS::SharedPtr<MTL::Device> device=NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    NS::SharedPtr<MTL::Library> library;
    explicit Library(const string& source){
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        NS::Error* error=nullptr;
        auto src=NS::String::string(source.c_str(),NS::UTF8StringEncoding);
        auto options=NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        // Fast math reassociates the affine dot product before FP16 rounding.
        options->setMathMode(MTL::MathModeSafe);
        library=NS::TransferPtr(device->newLibrary(src,options.get(),&error));
        if(!library) throw runtime_error(error->localizedDescription()->utf8String());
    }
    auto pipeline(const char* name) const {
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto fn=NS::TransferPtr(library->newFunction(NS::String::string(name,NS::UTF8StringEncoding)));
        if(!fn) throw runtime_error(string("Missing Metal kernel ")+name);
        NS::Error* error=nullptr;
        auto state=NS::TransferPtr(device->newComputePipelineState(fn.get(),&error));
        if(!state) throw runtime_error(error->localizedDescription()->utf8String());
        return state;
    }
};

struct Binding {
    enum Source {Input,Output,Scratch} source;
    size_t index;
};
constexpr Binding in(size_t i){return {Binding::Input,i};}
constexpr Binding out(size_t i){return {Binding::Output,i};}
constexpr Binding tmp(size_t i){return {Binding::Scratch,i};}
struct Dispatch {
    NS::SharedPtr<MTL::ComputePipelineState> kernel;
    MTL::Size groups,threads;
    vector<Binding> bindings;
    bool fence=true;
};
// One serial stream reuses this workspace. Recurrent state, checkpoints and
// externally visible outputs must survive the next pass and never alias it.
struct Workspace {
    static constexpr size_t capacity=4*(8192*2+4*260*4+2048*2);
    NS::SharedPtr<MTL::Buffer> buffer;
    static void activation(mx::Stream stream,A& dst){
        // Two alternating slots cover a chain of layers. An outstanding view,
        // snapshot or encoder reference keeps its slot unavailable for reuse.
        if(dst.dtype()==mx::float16 && dst.ndim()==2 && dst.shape(0)<=4 &&
           (dst.shape(1)==8192 || dst.shape(1)==4096 || dst.shape(1)==2048 ||
            dst.shape(1)==512 || dst.shape(1)==640)){
            static thread_local map<array<int,3>,array<optional<A>,2>> pool;
            for(auto& slot:pool[{stream.index,dst.shape(0),dst.shape(1)}]){
                if(!slot){
                    slot.emplace(dst.shape(),dst.dtype(),nullptr,vector<A>{});
                    slot->set_data(mx::allocator::malloc(dst.nbytes()));
                }
                if(slot->is_donatable()){
                    dst.copy_shared_buffer(*slot);
                    return;
                }
            }
        }
        dst.set_data(mx::allocator::malloc(dst.nbytes()));
    }
    static auto acquire(mx::Stream stream,MTL::Device* device,size_t size=capacity){
        static thread_local map<pair<mx::Stream,size_t>,Workspace> pools;
        auto& pool=pools[{stream,size}];
        if(!pool.buffer){
            pool.buffer=NS::TransferPtr(device->newBuffer(size,MTL::ResourceStorageModePrivate));
            if(!pool.buffer) throw runtime_error("Metal workspace allocation failed");
        }
        return pool.buffer;
    }
};
struct Plan final:mx::Primitive {
    vector<Dispatch> steps;
    NS::SharedPtr<MTL::Buffer> workspace;
    vector<size_t> offsets;
    Plan(vector<Dispatch> program,initializer_list<size_t> sizes):
        Primitive(mx::default_stream(mx::Device::gpu)),steps(std::move(program)){
        size_t used=0;
        for(auto size:sizes){
            used=(used+255)&~size_t(255);
            if(used>Workspace::capacity || size>Workspace::capacity-used)
                throw length_error("Metal decode workspace exceeded");
            offsets.push_back(used);
            used+=size;
        }
        if(used) workspace=Workspace::acquire(stream(),steps.front().kernel->device());
    }
    Plan(vector<Dispatch> program,vector<size_t> layout,size_t bytes):
        Primitive(mx::default_stream(mx::Device::gpu)),steps(std::move(program)),offsets(std::move(layout)){
        workspace=Workspace::acquire(stream(),steps.front().kernel->device(),bytes);
    }
    const char* name() const override { return "MetalDecode"; }
    void eval_cpu(const vector<A>&,vector<A>&) override {
        throw runtime_error("Metal decode requires GPU");
    }
    void eval_gpu(const vector<A>& inputs,vector<A>& outputs) override {
        auto& encoder=mx::metal::get_command_encoder(stream());
        for(auto& a:outputs) Workspace::activation(stream(),a);
        for(const auto& step:steps){
            encoder.set_compute_pipeline_state(step.kernel.get());
            int slot=0;
            for(auto b:step.bindings){
                switch(b.source){
                    case Binding::Input: encoder.set_input_array(inputs.at(b.index),slot); break;
                    case Binding::Output: encoder.set_output_array(outputs.at(b.index),slot); break;
                    case Binding::Scratch: encoder.set_buffer(workspace.get(),slot,offsets.at(b.index)); break;
                }
                ++slot;
            }
            encoder.dispatch_threadgroups(step.groups,step.threads);
            // The producer stream cannot infer hazards on raw Metal scratch storage.
            if(workspace && step.fence) encoder.barrier();
        }
    }
};
}
