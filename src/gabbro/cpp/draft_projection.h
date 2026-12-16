#pragma once
#include "metal_projection.h"
#include "embedding.h"

namespace native {
// The draft model uses four independent 128-column stripes for wide
// projections. The order within each stripe matters at FP16 rounding.
inline A draft_project(const Weights& w,const string& name,const A& x){
    int n=x.shape(0),k=x.shape(1);
    auto& packed=w.at(name+".weight");
    int width=packed.shape(0);
    if(n<=2 || width<2048) return project(w,name,x);
    if(w.formats.at(name)!=pair{64,4} || k%512 || width%8 || n>16 ||
       packed.shape()!=mx::Shape{width,k/8} || x.dtype()!=mx::float16)
        throw invalid_argument("Unexpected draft projection "+name);
    static auto pipeline=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void draft_matrix(device const half* x,device const uchar* weights,
        device const half* scales,device const half* biases,device const uint& K,
        device const uint& rows,device half* y,uint3 tile [[threadgroup_position_in_grid]],
        uint3 grid [[threadgroups_per_grid]],uint lane [[thread_index_in_simdgroup]],
        uint stripe [[simdgroup_index_in_threadgroup]]){
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint output=tile.x*8+r,token=tile.y*8+c;
        auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for(uint base=stripe*128;base<K;base+=512){
            for(uint j=0;j<16;j++){
                simdgroup_float8x8 a,b;
                for(uint i=0;i<2;i++){
                    uint index=output*K+base+16*c+16*i+j;
                    uint q=(weights[index/2]>>((j&1)*4))&15;
                    a.thread_elements()[i]=fma(float(q),float(scales[index/64]),float(biases[index/64]));
                    b.thread_elements()[i]=token+i<rows?float(x[(token+i)*K+base+16*r+j]):0.f;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
        }
        threadgroup float2 sums[128];
        sums[stripe*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!stripe){
            float2 total=sums[lane];
            for(uint s=1;s<4;s++) total+=sums[s*32+lane];
            for(uint i=0;i<2;i++) if(token+i<rows) y[(token+i)*grid.x*8+output]=half(total[i]);
        }
    })msl").pipeline("draft_matrix");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipeline,{size_t(width/8),size_t((n+7)/8),1},{128,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
    },initializer_list<size_t>{});
    return A({n,width},mx::float16,plan,{x,packed,w.at(name+".scales"),w.at(name+".biases"),A(k),A(n)});
}

inline A draft_norm(const A& x,const A& weight){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void draft_norm(device const half* x,device const float* scale,
        device const uint& width,device half* y,uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],uint count [[threads_per_threadgroup]]){
        threadgroup float partial[32];
        float sum=0;
        for(uint k=lane*4;k<width;k+=count*4)
            for(uint j=0;j<4;j++){
                float value=x[row*width+k+j];
                sum+=value*value;
            }
        sum=simd_sum(sum);
        if(lane%32==0) partial[lane/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<32){
            float total=simd_sum(lane<count/32?partial[lane]:0.f);
            if(!lane) partial[0]=precise::rsqrt(total/float(width)+1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane;i<width;i+=count)
            y[row*width+i]=half(float(x[row*width+i])*partial[0]*scale[i]);
    })msl").pipeline("draft_norm");
    int width=x.shape(1);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(0)),1,1},{width==2048?512u:1024u,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),mx::float16,plan,{mx::contiguous(x),weight,A(width)});
}

inline A draft_input(const Weights& w,const A& hidden,const A& ids){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void draft_add(device const half* projected,device const half* embedding,
        device half* h,uint i [[thread_position_in_grid]]){
        h[i]=projected[i]+embedding[i/8192*2048+i%2048];
    })msl").pipeline("draft_add");
    auto token=draft_norm(token_streams<1>(w,ids),w.prepared.at("mtp.pre_fc_norm_embedding.weight"));
    auto state=draft_norm(hidden,w.prepared.at("mtp.pre_fc_norm_hidden.weight"));
    auto emb=draft_project(w,"mtp.fc_embedding",token);
    auto projected=draft_project(w,"mtp.fc_hidden",mx::reshape(state,{-1,2048}));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{hidden.size()/256,1,1},{256,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(hidden.shape(),mx::float16,plan,{projected,emb});
}
}
