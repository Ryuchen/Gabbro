#pragma once
#include "tensor.h"
#include <deque>
#include <map>
#include <string>

namespace gbr::metal {
inline NS::String* string(const std::string& value){
    return NS::String::string(value.c_str(),NS::UTF8StringEncoding);
}

struct Pipelines {
    NS::SharedPtr<MTL::Library> library;
    std::map<std::string,NS::SharedPtr<MTL::ComputePipelineState>> kernels;
    MTL::Device* mtl_device(){return gpu();}
    MTL::Library* get_library(const std::string& name,const std::string& path){
        if(!library){
            auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            NS::Error* error=nullptr;
            library=NS::TransferPtr(gpu()->newLibrary(string(path+"/"+name+".metallib"),&error));
            if(!library) throw std::runtime_error(error->localizedDescription()->utf8String());
        }
        return library.get();
    }
    MTL::ComputePipelineState* get_kernel(const std::string& name,MTL::Library* lib){
        auto& pipeline=kernels[name];
        if(!pipeline){
            auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            NS::Error* error=nullptr;
            auto fn=NS::TransferPtr(lib->newFunction(string(name)));
            if(!fn) throw std::runtime_error("Missing kernel "+name);
            pipeline=NS::TransferPtr(gpu()->newComputePipelineState(fn.get(),&error));
            if(!pipeline) throw std::runtime_error(error->localizedDescription()->utf8String());
        }
        return pipeline.get();
    }
};
inline Pipelines& device(Device){
    static thread_local Pipelines pipelines;
    return pipelines;
}

#ifdef PROFILE_METAL
#include "profile.h"
#endif
class Encoder {
    // Activation slots and scratch are reused in dispatch order on one queue.
    static constexpr auto dispatchType=MTL::DispatchTypeSerial;
    struct Batch {
        NS::SharedPtr<MTL::CommandBuffer> commands;
        std::vector<allocator::Buffer> buffers;
    };
    NS::SharedPtr<MTL::CommandQueue> queue=NS::TransferPtr(gpu()->newCommandQueue());
    NS::SharedPtr<MTL::ComputeCommandEncoder> encoder;
    Batch current;
    std::deque<Batch> pending;
    std::map<std::pair<Shape,Dtype::Code>,Tensors> activations;
    size_t dispatches=0;
    void retire(bool wait){
        auto outstanding=[&]{return pending.size();};
        auto await_front=[&]{pending.front().commands->waitUntilCompleted();};
        auto completed=[&]{
            auto& cmd=pending.front().commands;
            if(cmd->status()==MTL::CommandBufferStatusError){
                auto message=std::string(cmd->error()->localizedDescription()->utf8String());
                pending.pop_front();
                throw std::runtime_error("Metal command failed: "+message);
            }
            return cmd->status()==MTL::CommandBufferStatusCompleted;
        };
        auto release_front=[&]{
#ifdef PROFILE_METAL
            auto& cmd=pending.front().commands;
            if(traceStep) fprintf(stderr,"cb %d %.9f %.9f\n",traceStep,cmd->GPUStartTime(),cmd->GPUEndTime());
#endif
            pending.pop_front();
        };
#include "rattle/command_retire.inc"
    }
public:
    MTL::CommandQueue* command_queue()const{return queue.get();}
    friend void allocate_activation(Encoder& commands,Tensor& dst){
        static_assert(dispatchType==MTL::DispatchTypeSerial);
        auto& slots=commands.activations[{dst.shape(),dst.dtype().code}];
        for(auto& slot:slots)
            if(borrow_activation(dst,slot)) return;
        auto& slot=slots.emplace_back(allocator::malloc(dst.nbytes()),dst.shape(),dst.dtype());
        borrow_activation(dst,slot);
    }
    MTL::CommandBuffer* get_command_buffer(){
        if(!current.commands){
            current.commands=NS::RetainPtr(queue->commandBuffer());
            if(!current.commands) throw std::runtime_error("Cannot create Metal command buffer");
        }
        return current.commands.get();
    }
    void end_encoding(){
        if(encoder){encoder->endEncoding();encoder.reset();}
    }
    void submit(bool wait){
        end_encoding();
        if(current.commands){
            pending.push_back(std::move(current));
            current={};
            pending.back().commands->commit();
            dispatches=0;
        }
        retire(wait);
        if(wait) activations.clear();
    }
    void drain() noexcept{
        end_encoding();
        if(current.commands) current.commands->commit();
        for(auto& batch:pending) batch.commands->waitUntilCompleted();
        if(current.commands) current.commands->waitUntilCompleted();
        pending.clear();
        activations.clear();
        current={};
        dispatches=0;
    }
    ~Encoder(){drain();}
    void checkpoint(bool decode){
        if(dispatches>=rattle::rattle_command_limit(decode,pending.size())) submit(false);
    }
    void set_compute_pipeline_state(MTL::ComputePipelineState* kernel){
#ifdef PROFILE_METAL
        if(sampled){
            end_encoding();
            encoder=NS::RetainPtr(get_command_buffer()->computeCommandEncoder(stage(kernel)));
        }else
#endif
        if(!encoder) encoder=NS::RetainPtr(get_command_buffer()->computeCommandEncoder(dispatchType));
        encoder->setComputePipelineState(kernel);
    }
    void set_buffer(MTL::Buffer* buffer,size_t slot,size_t offset=0){
        encoder->setBuffer(buffer,offset,slot);
    }
    void set_input_array(const Tensor& t,size_t slot,size_t offset=0){
        current.buffers.push_back(t.buffer());
        set_buffer(t.buffer().metal(),slot,t.offset()+offset);
    }
    void set_output_array(const Tensor& t,size_t slot,size_t offset=0){set_input_array(t,slot,offset);}
    template<class T> void set_bytes(const T& value,size_t slot){encoder->setBytes(&value,sizeof(T),slot);}
    template<class T> void set_bytes(const T* values,size_t count,size_t slot){encoder->setBytes(values,count*sizeof(T),slot);}
    void dispatch_threadgroups(MTL::Size grid,MTL::Size threads){
#ifdef PROFILE_METAL
        if(sampled && ops.back()=="affine_rows") ops.back()+="_"+std::to_string(grid.width);
#endif
        encoder->dispatchThreadgroups(grid,threads);
        dispatches++;
    }
    void dispatch_threads(MTL::Size grid,MTL::Size threads){
        encoder->dispatchThreads(grid,threads);
        dispatches++;
    }
    void barrier(){
        if constexpr(dispatchType==MTL::DispatchTypeConcurrent)
            encoder->memoryBarrier(MTL::BarrierScopeBuffers);
    }
};
inline Encoder& get_command_encoder(Stream){
    static thread_local Encoder encoder;
    return encoder;
}
}

namespace gbr {
inline void execute(const Tensors& values,bool wait,bool decode=false){
    auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto& commands=metal::get_command_encoder({});
    struct Frame {const Tensor* value;size_t next;};
    std::vector<Frame> stack;
    try{
        auto roots=values.size();
        auto push=[&](const Tensor& t){
            if(!t.has_primitive()) return false;
            stack.push_back({&t,0});
            return true;
        };
        auto visit_root=[&](unsigned i){return push(values[i]);};
        auto pending_inputs=[&]{return stack.back().next<stack.back().value->inputs().size();};
        auto visit_input=[&]{
            auto& frame=stack.back();
            return push(frame.value->inputs()[frame.next++]);
        };
        auto publish_node=[&]{
            stack.back().value->encode();
            commands.checkpoint(decode);
            stack.pop_back();
        };
#include "rattle/graph_execute.inc"
        commands.submit(wait);
    }catch(...){
        commands.drain();
        throw;
    }
}
inline void eval(const Tensors& values){execute(values,true);}
inline void eval(const Tensor& value){eval(Tensors{value});}
inline void async_eval(const Tensors& values){execute(values,false);}
template<class T> T Tensor::item()const{
    if(size()!=1 || sizeof(T)!=itemsize()) throw std::invalid_argument("Invalid tensor scalar");
    eval(*this);
    return *data<T>();
}
}
