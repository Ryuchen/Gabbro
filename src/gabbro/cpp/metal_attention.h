#pragma once
#include "kv_int8.h"
#include "qsa.h"

namespace native {
struct CacheWrite final:gbr::Primitive {
    CacheWrite():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "DecodeCacheWrite";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Cache write requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        static auto write=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void cache_rows(device const half* old,device const half* rows,device half* dst,
            constant uint& start,constant uint& count,constant uint& capacity,
            constant uint& head_stride,constant uint& row_stride,constant uint& first,
            constant uint& new_head_stride,constant uint& new_row_stride,
            uint3 gid [[thread_position_in_grid]],uint3 grid [[threads_per_grid]]){
            uint row=first+gid.y;
            uint index=(gid.z*capacity+row)*grid.x+gid.x;
            if(row>=start && row<start+count)
                dst[index]=rows[gid.z*new_head_stride+(row-start)*new_row_stride+gid.x];
            else if(row<start)
                dst[index]=old[gid.z*head_stride+row*row_stride+gid.x];
            else dst[index]=0;
        })msl").pipeline("cache_rows");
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

inline const string gqa_source=R"msl(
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
        float dot=0;
        for(uint i=0;i<8;i++) dot+=q[i]*float(kv_read(k+t*d.ks,lane*8+i));
        float score=simd_sum(dot),next=max(peak,score);
        float a=fast::exp(peak-next),b=fast::exp(score-next);
        peak=next;
        mass=mass*a+b;
        for(uint i=0;i<8;i++) values[i]=values[i]*a+b*float(kv_read(v+t*d.vs,lane*8+i));
    }
    void scan(device const half* query,device const half* k,device const half* v,
              device const bool* mask,constant Layout& d,uint row,uint lane,uint part,uint stride,uint start){
        uint head=row/d.rows,token=row%d.rows;
        float q[8];
        for(uint i=0;i<8;i++) q[i]=float(query[row*256+lane*8+i])*0.0625f;
        k+=(head/8)*d.kh;
        v+=(head/8)*d.vh;
        uint end=start+token+1;
        if(d.masked==2){
            uint words=(d.length+32*stride-1)/(32*stride);
            auto bits=reinterpret_cast<device const uint*>(mask)+(token*(stride/4)+part/4)*words;
            // Keep the original per-partition time order, including a partial tail.
            for(uint w=0;w<words;w++){
                for(uint active=bits[w];active;active&=active-1){
                    uint t=part+stride*(32*w+ctz(active));
                    if(t<end) visit(q,k,v,d,t,lane);
                }
            }
        }else{
            for(uint t=part;t<end;t+=stride)
                if(!d.masked || mask[token*d.length+t]) visit(q,k,v,d,t,lane);
        }
    }
};
kernel void gqa_blocks(device const half* q,device const half* k,device const half* v,
    device const bool* mask,constant Layout& d,device half* partial,device float2* stats,device const uint& start [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],uint3 tid [[thread_position_in_threadgroup]]){
    uint row=(group.x*8+tid.y)*d.rows+tid.z;
    Accumulator acc;
    acc.scan(q,k,v,mask,d,row,tid.x,group.z,d.parts,start);
    uint index=row*d.parts+group.z;
    if(!tid.x) stats[index]=float2(acc.peak,acc.mass);
    for(uint i=0;i<8;i++) partial[index*256+tid.x*8+i]=half(acc.values[i]);
}
kernel void gqa_finish(device const half* q,device const half* k,device const half* v,
    device const bool* mask,constant Layout& d,device const half* partial,device const float2* stats,
    device half* out,device const uint& start [[buffer(8)]],uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    uint row=group.x*d.rows+group.y;
    threadgroup float2 local[32];
    threadgroup float cross[1024];
    Accumulator acc;
    float multiplier=1.f,denom=0;
    if(d.parts==0){
        acc.scan(q,k,v,mask,d,row,lane,simd,32,start);
        if(!lane) local[simd]=float2(acc.peak,acc.mass);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 s=local[lane];
        multiplier=fast::exp(s.x-simd_max(s.x));
        denom=simd_sum(s.y*multiplier);
    }else{
        uint base=row*d.parts;
        float peak=-FLT_MAX;
        for(uint i=lane;i<d.parts;i+=32) peak=max(peak,stats[base+i].x);
        peak=simd_max(peak);
        for(uint i=0;i<d.parts;i+=32){
            float2 s=stats[base+i+lane];
            denom+=s.y*fast::exp(s.x-peak);
            uint block=base+i+simd;
            float scale=fast::exp(stats[block].x-peak);
            for(uint j=0;j<8;j++)
                acc.values[j]+=scale*float(partial[block*256+lane*8+j]);
        }
        denom=simd_sum(denom);
    }
    for(uint i=0;i<8;i++){
        cross[32*lane+simd]=acc.values[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float value=simd_sum(cross[32*simd+lane]*multiplier);
        if(!lane) out[row*256+simd*8+i]=half(denom==0?value:value/denom);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)msl";

struct Attention final:gbr::Primitive {
    int blocks;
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
        bool indexed=x.size()==5 && x[4].dtype()==gbr::float32;
        if(indexed && !blocks) throw invalid_argument("Indexed attention needs partitions");
        array<uint32_t,8> layout{uint32_t(x[1].shape(2)),uint32_t(n),uint32_t(blocks),uint32_t(x.size()==5?(indexed?2:1):0),
            uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        auto bind=[&](auto kernel,MTL::Buffer* buf=nullptr,size_t offset=0){
            e.set_compute_pipeline_state(kernel);
            for(int i=0;i<3;i++) e.set_input_array(x[i],i);
            if(buf) e.set_buffer(buf,3,offset);
            else e.set_input_array(x.size()==5?x[4]:x[0],3);
            e.set_input_array(x[3],8);
            e.set_bytes(layout,4);
        };
        if(blocks){
            size_t count=16*n*blocks;
            size_t stats=count*256*sizeof(uint16_t);
            size_t offset=stats+count*2*sizeof(float);
            int buckets=blocks/4,words=(x[1].shape(2)+32*blocks-1)/(32*blocks);
            size_t bytes=indexed?n*buckets*words*sizeof(uint32_t):0;
            auto scratch=Workspace::acquire(stream(),scan->device(),offset+bytes);
            if(indexed){
                if(buckets*words>2048) throw length_error("QSA partition index exceeds 256K");
                static auto topk=qsa_library().pipeline("attention_topk");
                e.set_compute_pipeline_state(topk.get());
                e.set_input_array(x[4],0);
                e.set_input_array(x[3],1);
                e.set_bytes(int(x[4].shape(1)),2);
                e.set_bytes(buckets,3);
                e.set_bytes(words,4);
                e.set_buffer(scratch.get(),5,offset);
                e.dispatch_threadgroups({size_t(n),1,1},{256,1,1});
                // All scan groups consume the same per-row Top-K result.
                e.barrier();
            }
            bind(scan.get(),indexed?scratch.get():nullptr,offset);
            e.set_buffer(scratch.get(),5,0);
            e.set_buffer(scratch.get(),6,stats);
            e.dispatch_threadgroups({2,1,size_t(blocks)},{32,8,size_t(n)});
            e.barrier();
            bind(finish.get(),indexed?scratch.get():nullptr,offset);
            e.set_buffer(scratch.get(),5,0);
            e.set_buffer(scratch.get(),6,stats);
        }else{
            bind(finish.get());
            e.set_input_array(x[0],5);
            e.set_input_array(x[0],6);
        }
        e.set_output_array(y[0],7);
        e.dispatch_threadgroups({16,size_t(n),1},{1024,1,1});
        if(blocks) e.barrier();
    }
};
inline int partitions(int len){
    return len<1024?0:len==1024?64:len<=8192?128:len<=32768?256:len<=65536?512:1024;
}
// A window shares one softmax partition count. Crossing a threshold
// changes the reduction order of rows before the threshold.
inline int verification_depth(int offset,int depth){
    while(depth>0 && partitions(offset+1)!=partitions(offset+1+depth)) --depth;
    return depth;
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
