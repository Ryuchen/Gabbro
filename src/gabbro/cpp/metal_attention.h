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
        int rank=old.ndim(),width=0,count=0,capacity=0;
        auto set_axes=[&](int axis,int feature){
            width=old.shape(feature);
            count=x[1].shape(axis);
            capacity=dst.shape(axis);
        };
        bool reuse=rattle::rattle_kv_reuse(old.shape()==dst.shape(),false,old.flags().row_contiguous,old.is_donatable());
        auto old_stride=[&](unsigned i){return old.strides(i);};
        auto new_stride=[&](unsigned i){return x[1].strides(i);};
        auto reuse_storage=[&]{dst.copy_shared_buffer(old);};
        auto allocate_storage=[&]{dst.set_data(gbr::allocator::malloc(dst.nbytes()));};
        auto encode_write=[&](int heads,int base,int pitch,int input_base,int input_pitch){
            program::write_cache(e,write.get(),old,x[1],dst,x[2],count,capacity,base,pitch,
                                 reuse?&x[2]:nullptr,input_base,input_pitch);
            cache_dispatch(e,false,reuse,count,capacity,heads,width);
        };
#include "rattle/cache_write.inc"
    }
};

struct Attention final:gbr::Primitive {
    unsigned blocks;
    explicit Attention(int parts):Primitive(gbr::default_stream(gbr::Device::gpu)),blocks(parts){}
    const char* name() const override{return "DecodeAttention";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        int pitch=x[1].shape(3);
        auto packed_rows=[&]{run<true>(x,y);};
        auto plain_rows=[&]{run<false>(x,y);};
#include "rattle/kv_variant.inc"
    }
    template<bool packed> void run(const vector<A>& x,vector<A>& y){
        static Library lib(rattle::msl::kv(packed)+rattle::msl::gqa);
        static auto scan=lib.pipeline(rattle::msl::entry::gqa_blocks),finish=lib.pipeline(rattle::msl::entry::gqa_finish);
        auto& e=gbr::metal::get_command_encoder(stream());
        unsigned rows=x[0].shape(2),capacity=x[1].shape(2);
        auto inputs=x.size();
        unsigned mask_slot=0;
        array<uint32_t,8> layout;
        auto configure=[&]{
            auto bind_mask=[&](unsigned i){mask_slot=i;return x[i].dtype()==gbr::uint32;};
            auto key_stride=[&](int axis){return x[1].strides(axis);};
            auto value_stride=[&](int axis){return x[2].strides(axis);};
            auto set_layout=[&](unsigned i,unsigned value){layout[i]=value;};
#include "rattle/kv_layout.inc"
        };
        bool indexed=configure();
        const auto& mask=x[mask_slot];
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        NS::SharedPtr<MTL::Buffer> scratch;
        size_t stats;
        auto bind_scan=[&](size_t bytes,size_t offset){
            scratch=Workspace::acquire(stream(),scan->device(),bytes);
            stats=offset;
            program::scan_attention(e,scan.get(),x[0],x[1],x[2],mask,layout,scratch.get(),stats,x[3]);
        };
        auto scan_grid=[&](size_t x,size_t y,size_t z,size_t tx,size_t ty,size_t groups){
            e.dispatch_threadgroups({x,y,z},{tx,ty,groups});
        };
        auto synchronize=[&]{e.barrier();};
        auto bind_finish=[&]{
            program::merge_attention(e,finish.get(),x[0],x[1],x[2],mask,layout,scratch.get(),stats,y[0],x[3]);
        };
        auto bind_direct=[&]{
            program::direct_attention(e,finish.get(),x[0],x[1],x[2],mask,layout,y[0],x[3]);
        };
        auto finish_grid=[&](size_t heads,size_t rows,size_t threads){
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
    static thread_local map<int,shared_ptr<Attention>> plans;
    bool masked=mask.has_value();
    vector<A> x;
    auto bind_query=[&]{x.push_back(gbr::contiguous(q));};
    auto bind_keys=[&]{x.push_back(k);};
    auto bind_values=[&]{x.push_back(v);};
    auto bind_start=[&]{x.push_back(start);};
    auto bind_mask=[&]{x.push_back(*mask);};
    auto cached=[&](int parts){return plans.contains(parts);};
    auto prepare=[&](int parts){plans.emplace(parts,make_shared<Attention>(parts));};
    auto select=[&]{
#include "rattle/attention_inputs.inc"
    };
    int parts=select();
    return A(q.shape(),q.dtype(),plans.at(parts),std::move(x));
}
}
