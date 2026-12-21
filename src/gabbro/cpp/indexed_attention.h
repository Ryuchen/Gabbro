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
        int pitch=x[1].shape(3);
        auto packed_rows=[&]{run<true>(x,y);};
        auto plain_rows=[&]{run<false>(x,y);};
#include "rattle/kv_variant.inc"
    }
    template<bool packed> void run(const vector<A>& x,vector<A>& y){
        static auto kernel=Library(rattle::msl::kv(packed)+sparse_tiles_source).pipeline("indexed_attention");
        auto& e=gbr::metal::get_command_encoder(stream());
        array<uint32_t,6> dims;
        auto rows=x[0].shape(2);
        auto key_stride=[&](unsigned i){return x[1].strides(i);};
        auto value_stride=[&](unsigned i){return x[2].strides(i);};
        auto set_layout=[&](unsigned i,unsigned value){dims[i]=value;};
#include "rattle/indexed_layout.inc"
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        program::indexed_attention(e,kernel.get(),x[0],x[1],x[2],x[3],dims,y[0],dims[0]);
    }
};
inline A indexed_attention(const A& q,const A& k,const A& v,const A& blocks,int offset){
    return A(q.shape(),gbr::float16,make_shared<IndexedAttention>(offset),
             {gbr::contiguous(q),k,v,gbr::contiguous(blocks)});
}
}
