#pragma once
#include "metal_plan.h"

namespace native {
template<bool PackedQuery=false>
inline A rms(const A& x,const A& weight){
    static auto kernel=Library(string(PackedQuery?"#define PACKED_QUERY 1\n":"#define PACKED_QUERY 0\n")+R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void attention_rms(device const half* x,device const float* scale,device half* y,
        uint lane [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]],
        uint3 groups [[threadgroups_per_grid]],uint3 size [[threads_per_threadgroup]]){
        uint width=size.x*4,base=group.x*width+lane*4;
        uint src=base;
        #if PACKED_QUERY
        // Input [token, head, query | gate], output [head, token, query].
        src=(group.x*16+group.y)*512+lane*4;
        base+=group.y*groups.x*width;
        #endif
        float sum=0;
        for(uint i=0;i<4;i++){
            float v=x[src+i];
            sum+=v*v;
        }
        threadgroup float partial[2];
        sum=simd_sum(sum);
        if(lane%32==0) partial[lane/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv=precise::rsqrt((partial[0]+(width==256?partial[1]:0.f))/float(width)+1e-6f);
        for(uint i=0;i<4;i++) y[base+i]=half((float(x[src+i])*inv)*scale[lane*4+i]);
    })msl").pipeline("attention_rms");
    size_t width=weight.size();
    if constexpr(PackedQuery){
        if(x.ndim()!=2 || x.shape(1)!=8192 || width!=256 || x.dtype()!=mx::float16)
            throw invalid_argument("Unexpected packed query shape");
    }
    auto shape=PackedQuery?mx::Shape{1,16,x.shape(0),256}:x.shape();
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{PackedQuery?size_t(x.shape(0)):x.size()/width,PackedQuery?16u:1u,1},{width/4,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(shape,mx::float16,plan,{mx::contiguous(x),weight});
}

inline const string rope_body=R"metal(
            uint i=thread_position_in_grid.x,j=i%WIDTH;
            if(j>=64){y[i]=x[i];return;}
            if(j>=32)return;
            float a=float(offset+STRIDE*((i/WIDTH)%n))*freq[j],c=metal::cos(a),s=metal::sin(a);
            float l=x[i],r=x[i+32];
            y[i]=half(l*c-r*s);y[i+32]=half(r*c+l*s);
        )metal";
inline A rope(const A& x,const A& freq,const A& offset,int stride){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void rotate_heads(device const half* x,device const float* freq,device const int& offset,
        device const int& STRIDE,device half* y,uint3 thread_position_in_grid [[thread_position_in_grid]],
        uint3 size [[threads_per_threadgroup]],uint3 groups [[threadgroups_per_grid]]){
        uint WIDTH=size.x,n=groups.x;
        thread_position_in_grid.x+=thread_position_in_grid.y*n*WIDTH;
    )msl"+rope_body+"}").pipeline("rotate_heads");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(2)),size_t(x.shape(1)),1},{size_t(x.shape(3)),1,1},
         {in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),mx::float16,plan,{x,freq,offset,A(stride)});
}

inline A attention_gate(const A& query,const A& attended){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void gate_heads(device const half* query,device const half* attended,device half* y,
        uint3 group [[threadgroup_position_in_grid]],uint3 groups [[threadgroups_per_grid]],
        uint lane [[thread_index_in_threadgroup]]){
        uint row=group.y*16+group.x;
        half gate=query[row*512+256+lane];
        auto t=1/(1+precise::exp(abs(gate)));
        half scale=gate<0?t:1-t;
        y[row*256+lane]=scale*attended[(group.x*groups.y+group.y)*256+lane];
    })msl").pipeline("gate_heads");
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=query.shape(0);
    auto& plan=plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{16,size_t(n),1},{256,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A({n,4096},mx::float16,plan,{query,attended});
}
}
