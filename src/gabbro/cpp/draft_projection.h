#pragma once
#include "metal_projection.h"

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
}
