#pragma once
#include "kv_int8.h"
#include "sparse_tiles.h"

namespace native {
// The QSA-72 path processes 512 selected four-token blocks. The last
// incomplete block has its own softmax update after the 32 full tiles.
struct IndexedAttention final:gbr::Primitive {
    int offset;
    explicit IndexedAttention(int start):Primitive(gbr::default_stream(gbr::Device::gpu)),offset(start){}
    const char* name() const override{return "IndexedAttention";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Indexed attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        if(x[1].shape(3)==packed_width) run<true>(x,y);
        else run<false>(x,y);
    }
    template<bool packed> void run(const vector<A>& x,vector<A>& y){
        static auto kernel=Library(kv_source(packed)+sparse_tiles_source).pipeline("indexed_attention");
        auto& e=gbr::metal::get_command_encoder(stream());
        array<uint32_t,6> dims{uint32_t(x[0].shape(2)),uint32_t(offset),
            uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),
            uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        e.set_compute_pipeline_state(kernel.get());
        for(int i=0;i<4;i++) e.set_input_array(x[i],i);
        e.set_bytes(dims,4);
        e.set_output_array(y[0],5);
        e.dispatch_threadgroups({dims[0],2,1},{128,1,1});
    }
};
inline A indexed_attention(const A& q,const A& k,const A& v,const A& blocks,int offset){
    return A(q.shape(),gbr::float16,make_shared<IndexedAttention>(offset),
             {gbr::contiguous(q),k,v,gbr::contiguous(blocks)});
}
}
