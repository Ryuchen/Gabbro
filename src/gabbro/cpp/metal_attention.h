#pragma once
#include "metal_plan.h"

namespace native {
struct CacheWrite final:mx::Primitive {
    int start;
    explicit CacheWrite(int offset):Primitive(mx::default_stream(mx::Device::gpu)),start(offset){}
    const char* name() const override{return "DecodeCacheWrite";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Cache write requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        static auto write=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void cache_rows(device const half* old,device const half* rows,device half* dst,
            constant uint& start,constant uint& count,constant uint& capacity,
            constant uint& head_stride,constant uint& row_stride,constant uint& first,
            uint3 gid [[thread_position_in_grid]],uint3 grid [[threads_per_grid]]){
            uint row=first+gid.y;
            uint index=(gid.z*capacity+row)*grid.x+gid.x;
            if(row>=start && row<start+count)
                dst[index]=rows[(gid.z*count+row-start)*grid.x+gid.x];
            else if(row<start)
                dst[index]=old[gid.z*head_stride+row*row_stride+gid.x];
            else dst[index]=0;
        })msl").pipeline("cache_rows");
        auto& e=mx::metal::get_command_encoder(stream());
        auto& old=x[0];
        auto& dst=y[0];
        int axis=old.ndim()-2,width=old.shape(axis+1),count=x[1].shape(axis),capacity=dst.shape(axis);
        bool reuse=old.shape()==dst.shape() && old.flags().row_contiguous && old.is_donatable();
        if(reuse) dst.copy_shared_buffer(old);
        else dst.set_data(mx::allocator::malloc(dst.nbytes()));
        e.set_compute_pipeline_state(write.get());
        e.set_input_array(old,0);
        e.set_input_array(x[1],1);
        e.set_output_array(dst,2);
        e.set_bytes(start,3);
        e.set_bytes(count,4);
        e.set_bytes(capacity,5);
        e.set_bytes(axis?int(old.strides(1)):0,6);
        e.set_bytes(int(old.strides(axis)),7);
        e.set_bytes(reuse?start:0,8);
        e.dispatch_threadgroups({1,size_t(reuse?count:capacity),axis?2ul:1ul},{size_t(width),1,1});
    }
};

// MLX 0.32.5 metallib ABI. Partition boundaries affect FP16 partial rounding.
struct Attention final:mx::Primitive {
    int blocks;
    MTL::ComputePipelineState *first,*reduce=nullptr;
    Attention(int parts,bool causal,bool mask,bool narrow):Primitive(mx::default_stream(mx::Device::gpu)),blocks(parts){
        auto& device=mx::metal::device(mx::Device::gpu);
        bool off=false;
        int window=0;
        string kernel=blocks?"sdpa_vector_2pass_1_float16_t_256_256":"sdpa_vector_float16_t_256_256";
        if(narrow) kernel+="_tk1";
        string key="gabbro_"+kernel+to_string(blocks)+(mask?"mask":causal?"causal":"all");
        first=device.get_kernel(kernel,key,{
            {&mask,MTL::DataTypeBool,20},{&off,MTL::DataTypeBool,21},
            {&causal,MTL::DataTypeBool,22},{&mask,MTL::DataTypeBool,23},
            {&off,MTL::DataTypeBool,24},{&off,MTL::DataTypeBool,25},
            {&blocks,MTL::DataTypeInt,26},{&window,MTL::DataTypeInt,27}});
        if(blocks) reduce=device.get_kernel("sdpa_vector_2pass_2_float16_t_256");
    }
    const char* name() const override{return "DecodeAttention";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        auto& e=mx::metal::get_command_encoder(stream());
        int n=x[0].shape(2),len=x[1].shape(2);
        y[0].set_data(mx::allocator::malloc(y[0].nbytes()));
        e.set_compute_pipeline_state(first);
        for(int i=0;i<3;i++) e.set_input_array(x[i],i);
        vector<A> scratch;
        int shift=blocks?2:0;
        if(blocks){
            for(int i=0;i<3;i++){
                A a({16*n*blocks*(i?1:256)},i?mx::float32:mx::float16,nullptr,{});
                a.set_data(mx::allocator::malloc(a.nbytes()));
                e.set_output_array(a,i+3);
                scratch.push_back(a);
            }
        }else{
            e.set_output_array(y[0],3);
            e.set_bytes(8,4);
        }
        e.set_bytes(len,5+shift);
        for(int i=1;i<=2;i++){
            e.set_bytes(size_t(x[i].strides(1)),4+2*i+shift);
            e.set_bytes(size_t(x[i].strides(2)),5+2*i+shift);
        }
        e.set_bytes(1.f/16,10+shift);
        if(x.size()==4){
            e.set_input_array(x[3],13);
            e.set_bytes(1,15);
            e.set_bytes(len,16);
            e.set_bytes(0,17);
        }
        MTL::Size grid(16,n,1),threads(1024,1,1);
        if(blocks){
            e.dispatch_threadgroups({2,1,size_t(blocks)},{32,8,size_t(n)});
            e.set_compute_pipeline_state(reduce);
            for(int i=0;i<3;i++) e.set_input_array(scratch[i],i);
            e.set_output_array(y[0],3);
            e.set_bytes(blocks,4);
            for(auto& a:scratch) e.add_temporary(a);
        }
        e.dispatch_threadgroups(grid,threads);
    }
};
inline A attention(const A& q,const A& k,const A& v,const optional<A>& mask){
    int len=k.shape(2);
    int parts=len<1024?0:len==1024?64:len<=8192?128:len<=32768?256:len<=65536?512:1024;
    int mode=mask?(q.shape(2)==4?3:2):q.shape(2)>1?1:0;
    static thread_local map<pair<int,int>,shared_ptr<Attention>> plans;
    auto& plan=plans[{parts,mode}];
    if(!plan) plan=make_shared<Attention>(parts,mode==1,mode>=2,mode==3);
    vector<A> x{mx::contiguous(q),k,v};
    if(mask) x.push_back(mx::contiguous(*mask));
    return A(q.shape(),q.dtype(),plan,std::move(x));
}
}
