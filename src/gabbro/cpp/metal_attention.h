#pragma once
#include "rattle/decode.h"
#include "cache_rows.h"
#include "kv_int8.h"

namespace native {
struct CacheWrite final:gbr::Primitive {
    CacheWrite():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "DecodeCacheWrite";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Cache write requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        static auto write=Library(cache_rows_source).pipeline("cache_rows");
        auto& e=gbr::metal::get_command_encoder(stream());
        auto& old=x[0];
        auto& dst=y[0];
        int axis=old.ndim()-2,width=old.shape(axis+1),count=x[1].shape(axis),capacity=dst.shape(axis);
        bool reuse=old.shape()==dst.shape() && old.flags().row_contiguous && old.is_donatable();
        if(reuse) dst.copy_shared_buffer(old);
        else dst.set_data(gbr::allocator::malloc(dst.nbytes()));
        e.set_compute_pipeline_state(write.get());
        e.set_input_array(old,0);
        e.set_input_array(x[1],1);
        e.set_output_array(dst,2);
        e.set_input_array(x[2],3);
        e.set_bytes(count,4);
        e.set_bytes(capacity,5);
        e.set_bytes(axis?int(old.strides(1)):0,6);
        e.set_bytes(int(old.strides(axis)),7);
        if(reuse) e.set_input_array(x[2],8);
        else e.set_bytes(0,8);
        e.set_bytes(axis?int(x[1].strides(1)):0,9);
        e.set_bytes(int(x[1].strides(axis)),10);
        e.dispatch_threadgroups({1,size_t(reuse?count:capacity),axis?2ul:1ul},{size_t(width),1,1});
    }
};

inline const string gqa_source=string()+R"msl(
#include <metal_stdlib>
using namespace metal;
struct Layout {
    uint length,rows,parts,masked,kh,ks,vh,vs;
};
struct Accumulator {
    float peak=-FLT_MAX;
    float mass=0;
    float values[8]={};
    void visit(thread const float* q,device const half* k,device const half* v,
               constant Layout& d,uint t,uint lane){
)msl"+rattle::gqa_visit+R"msl(
    }
    void scan(device const half* query,device const half* k,device const half* v,
              device const bool* mask,constant Layout& d,uint row,uint lane,uint part,uint stride,uint start,uint task){
)msl"+rattle::gqa_scan+R"msl(
    }
};
kernel void gqa_blocks(device const half* q,device const half* k,device const half* v,
    device const bool* mask,constant Layout& d,device half* partial,device float2* stats,device const uint& start [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],uint3 tid [[thread_position_in_threadgroup]]){
)msl"+rattle::gqa_blocks+R"msl(
}
kernel void gqa_finish(device const half* q,device const half* k,device const half* v,
    device const bool* mask,constant Layout& d,device const half* partial,device const float2* stats,
    device half* out,device const uint& start [[buffer(8)]],uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
)msl"+rattle::gqa_finish+R"msl(
}
)msl";

struct Attention final:gbr::Primitive {
    unsigned blocks;
    explicit Attention(int parts):Primitive(gbr::default_stream(gbr::Device::gpu)),blocks(parts){}
    const char* name() const override{return "DecodeAttention";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        if(x[1].shape(3)==packed_width) run<true>(x,y);
        else run<false>(x,y);
    }
    template<bool packed> void run(const vector<A>& x,vector<A>& y){
        static Library lib(kv_source(packed)+gqa_source);
        static auto scan=lib.pipeline("gqa_blocks"),finish=lib.pipeline("gqa_finish");
        auto& e=gbr::metal::get_command_encoder(stream());
        int n=x[0].shape(2);
        array<uint32_t,8> layout{uint32_t(x[1].shape(2)),uint32_t(n),uint32_t(blocks),uint32_t(x.size()==5?(x[4].dtype()==gbr::uint32?2:1):0),
            uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        auto bind=[&](auto kernel){
            e.set_compute_pipeline_state(kernel);
            for(int i=0;i<3;i++) e.set_input_array(x[i],i);
            e.set_input_array(x.size()==5?x[4]:x[0],3);
            e.set_input_array(x[3],8);
            e.set_bytes(layout,4);
        };
        unsigned rows=n;
        bool indexed=layout[3]==2;
        NS::SharedPtr<MTL::Buffer> scratch;
        size_t stats;
        auto bind_partials=[&](auto kernel){
            bind(kernel);
            e.set_buffer(scratch.get(),5,0);
            e.set_buffer(scratch.get(),6,stats);
        };
        auto bind_scan=[&](size_t bytes,size_t offset){
            scratch=Workspace::acquire(stream(),scan->device(),bytes);
            stats=offset;
            bind_partials(scan.get());
        };
        auto scan_grid=[&](size_t x,size_t y,size_t z,size_t groups){
            e.dispatch_threadgroups({x,y,z},{32,8,groups});
        };
        auto synchronize=[&]{e.barrier();};
        auto bind_finish=[&]{bind_partials(finish.get());};
        auto bind_direct=[&]{
            bind(finish.get());
            e.set_input_array(x[0],5);
            e.set_input_array(x[0],6);
        };
        auto finish_grid=[&](size_t heads,size_t rows,size_t threads){
            e.set_output_array(y[0],7);
            e.dispatch_threadgroups({heads,rows,1},{threads,1,1});
        };
#include "rattle/attention_dispatch.inc"
    }
};
inline int partitions(unsigned len){
    return rattle::rattle_partitions(unsigned(len));
}
// A window shares one softmax partition count. Crossing a threshold
// changes the reduction order of rows before the threshold.
inline int verification_depth(unsigned offset,unsigned depth){
    return rattle::rattle_verification_depth(unsigned(offset), unsigned(depth));
}
inline A attention(const A& q,const A& k,const A& v,const optional<A>& mask,int len,const A& start){
    int parts=partitions(len);
    static thread_local map<int,shared_ptr<Attention>> plans;
    auto& plan=plans[parts];
    if(!plan) plan=make_shared<Attention>(parts);
    vector<A> x{gbr::contiguous(q),k,v,start};
    if(mask) x.push_back(*mask);
    return A(q.shape(),q.dtype(),plan,std::move(x));
}
}
