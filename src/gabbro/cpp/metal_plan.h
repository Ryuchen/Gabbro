#pragma once
#include "base.h"
#include "rattle/entries.h"
#include <map>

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

inline void cache_dispatch(auto& encoder,bool index,bool reuse,size_t count,size_t capacity,
                           size_t heads,size_t width){
    auto write_grid=[&](size_t x,size_t y,size_t z,size_t threads){
        encoder.dispatch_threadgroups({x,y,z},{threads,1,1});
    };
#include "rattle/cache_dispatch.inc"
}

struct Binding {
    enum Source {Input,Output,Scratch} source;
    size_t index;
};
static_assert(Binding::Input==0 && Binding::Output==1 && Binding::Scratch==2);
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
    inline static const size_t capacity=rattle::rattle_mix_bytes(rattle::model::verification_rows,0);
    NS::SharedPtr<MTL::Buffer> buffer;
    static size_t layout(size_t start,size_t limit,initializer_list<size_t> sizes,auto bind_region){
        size_t count=sizes.size(),used=start;
        auto start_bytes=[&]{return start;};
        auto byte_limit=[&]{return limit;};
        auto region_size=[&](unsigned i){return sizes.begin()[i];};
        auto layout_overflow=[]{throw length_error("Metal decode workspace exceeded");};
        auto total_bytes=[&](size_t bytes){used=bytes;};
#include "rattle/scratch_layout.inc"
        return used;
    }
    static void activation(gbr::Stream stream,A& dst){
        using Pool=array<optional<A>,2>;
        bool matrix=dst.dtype()==gbr::float16 && dst.ndim()==2;
        int rows=matrix?dst.shape(0):0,width=matrix?dst.shape(1):0;
        constexpr auto slots=tuple_size_v<Pool>;
        auto slot_at=[&](unsigned i)->optional<A>&{
            static thread_local map<array<int,3>,Pool> pool;
            return pool[{stream.index,rows,width}][i];
        };
        auto present=[&](unsigned i){return slot_at(i).has_value();};
        auto create_slot=[&](unsigned i){
            auto& slot=slot_at(i).emplace(dst.shape(),dst.dtype(),nullptr,vector<A>{});
            slot.set_data(gbr::allocator::malloc(dst.nbytes()));
        };
        auto try_slot=[&](unsigned i){return borrow_activation(dst,*slot_at(i));};
        auto allocate_output=[&]{allocate_activation(gbr::metal::get_command_encoder(stream),dst);};
#include "rattle/activation_pool.inc"
    }
    static auto acquire(gbr::Stream stream,MTL::Device* device,size_t size=capacity,bool grow=false){
        static thread_local map<pair<gbr::Stream,size_t>,Workspace> pools;
        Workspace* pool=nullptr;
        auto requested_bytes=[&]{return size;};
        auto select_pool=[&](size_t key)->size_t{
            pool=&pools[{stream,key}];
            return pool->buffer?pool->buffer->length():0;
        };
        auto allocate_workspace=[&](size_t bytes){
            pool->buffer=NS::TransferPtr(device->newBuffer(bytes,MTL::ResourceStorageModePrivate));
            if(!pool->buffer) throw runtime_error("Metal workspace allocation failed");
        };
#include "rattle/workspace_pool.inc"
        return pool->buffer;
    }
};
struct Plan final:gbr::Primitive {
    vector<Dispatch> steps;
    NS::SharedPtr<MTL::Buffer> workspace;
    vector<size_t> offsets;
    Plan(vector<Dispatch> program,initializer_list<size_t> sizes):
        Primitive(gbr::default_stream(gbr::Device::gpu)),steps(std::move(program)){
        auto used=Workspace::layout(0,Workspace::capacity,sizes,[&](size_t offset){
            offsets.push_back(offset);
        });
        if(used) workspace=Workspace::acquire(stream(),steps.front().kernel->device());
    }
    Plan(vector<Dispatch> program,vector<size_t> layout,size_t bytes,bool grow=false):
        Primitive(gbr::default_stream(gbr::Device::gpu)),steps(std::move(program)),offsets(std::move(layout)){
        workspace=Workspace::acquire(stream(),steps.front().kernel->device(),bytes,grow);
    }
    const char* name() const override { return "MetalDecode"; }
    void eval_cpu(const vector<A>&,vector<A>&) override {
        throw runtime_error("Metal decode requires GPU");
    }
    void eval_gpu(const vector<A>& inputs,vector<A>& outputs) override {
        auto& encoder=gbr::metal::get_command_encoder(stream());
        size_t output_count=outputs.size(),step_count=steps.size();
        bool scratch=bool(workspace);
        auto prepare_output=[&](unsigned i){Workspace::activation(stream(),outputs[i]);};
        const Dispatch* step=nullptr;
        auto begin_step=[&](unsigned i){
            step=&steps[i];
            encoder.set_compute_pipeline_state(step->kernel.get());
            return step->bindings.size();
        };
        auto binding_source=[&](unsigned slot){return step->bindings[slot].source;};
        auto bind_input=[&](unsigned slot){
            encoder.set_input_array(inputs.at(step->bindings[slot].index),slot);
        };
        auto bind_output=[&](unsigned slot){
            encoder.set_output_array(outputs.at(step->bindings[slot].index),slot);
        };
        auto bind_scratch=[&](unsigned slot){
            encoder.set_buffer(workspace.get(),slot,offsets.at(step->bindings[slot].index));
        };
        auto dispatch_step=[&]{
            encoder.dispatch_threadgroups(step->groups,step->threads);
            return step->fence;
        };
        // The producer stream cannot infer hazards on raw Metal scratch storage.
        auto scratch_barrier=[&]{encoder.barrier();};
#include "rattle/encode_plan.inc"
    }
};

template<size_t N,class Build>
shared_ptr<Plan> row_program(array<shared_ptr<Plan>,N>& plans,unsigned rows,Build build){
    constexpr size_t capacity=N;
    auto available=[&](unsigned i){return bool(plans.at(i));};
    auto create=[&]{return make_shared<Plan>(vector<Dispatch>{build()},initializer_list<size_t>{});};
    auto save=[&](unsigned i,const shared_ptr<Plan>& plan){plans.at(i)=plan;};
    auto cached=[&](unsigned i){return plans.at(i);};
#include "rattle/row_program.inc"
}
}
#include "rattle/programs.h"
