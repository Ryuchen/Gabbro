#pragma once
#include "base.h"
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
};
struct Plan final:mx::Primitive {
    vector<Dispatch> steps;
    vector<NS::SharedPtr<MTL::Buffer>> scratch;
    Plan(vector<Dispatch> program,initializer_list<size_t> sizes):
        Primitive(mx::default_stream(mx::Device::gpu)),steps(std::move(program)){
        for(auto size:sizes){
            auto buffer=NS::TransferPtr(steps.front().kernel->device()->newBuffer(size,MTL::ResourceStorageModePrivate));
            if(!buffer) throw runtime_error("Metal plan allocation failed");
            scratch.push_back(buffer);
        }
    }
    const char* name() const override { return "MetalDecode"; }
    void eval_cpu(const vector<A>&,vector<A>&) override {
        throw runtime_error("Metal decode requires GPU");
    }
    void eval_gpu(const vector<A>& inputs,vector<A>& outputs) override {
        auto& encoder=mx::metal::get_command_encoder(stream());
        for(auto& a:outputs) a.set_data(mx::allocator::malloc(a.nbytes()));
        for(const auto& step:steps){
            encoder.set_compute_pipeline_state(step.kernel.get());
            int slot=0;
            for(auto b:step.bindings){
                switch(b.source){
                    case Binding::Input: encoder.set_input_array(inputs.at(b.index),slot); break;
                    case Binding::Output: encoder.set_output_array(outputs.at(b.index),slot); break;
                    case Binding::Scratch: encoder.set_buffer(scratch.at(b.index).get(),slot); break;
                }
                ++slot;
            }
            encoder.dispatch_threadgroups(step.groups,step.threads);
            // The producer stream cannot infer hazards on raw Metal scratch storage.
            encoder.barrier();
        }
    }
};
}
