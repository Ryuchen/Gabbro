#pragma once
#include "hc_decode.h"

namespace native {
inline string affine_source(int inputs,int outputs,int bits){
    return "constant constexpr int INPUTS="+to_string(inputs)+",OUTPUTS="+to_string(outputs)+
           ",BITS="+to_string(bits)+R"msl(;
kernel void affine_rows(device const half* x,device const uchar* weights,
                     device const half* scales,device const half* biases,
                     device half* logits,
#ifdef DRAFT_ROWS
                     device const int* selection,
#endif
                     uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    constexpr int width=(INPUTS==256?1:2)*hc_pack_factor<BITS>();
    uint base=group.x*8+simd*4;
    if(base>=OUTPUTS) return;
    float acc[4]={};
    for(uint k=lane*width;k<INPUTS;k+=32*width){
        float v[width];
        float sum=hc_load_vector<half,width,BITS>(x+group.y*INPUTS+k,v);
        for(uint i=0;i<4;i++){
            uint row=base+i;
#ifdef DRAFT_ROWS
            if(row>=uint(selection[0])) row=selection[2+row-selection[0]];
#endif
            uint g=row*(INPUTS/64)+k/64;
            acc[i]+=hc_qdot<width,BITS>(weights+row*(INPUTS*BITS/8)+k*BITS/8,v,scales[g],biases[g],sum);
        }
    }
    for(uint i=0;i<4;i++){
        float value=simd_sum(acc[i]);
        if(!lane) logits[group.y*OUTPUTS+base+i]=half(value);
    }
}
)msl";
}

inline A project(const Weights& w,const string& name,const A& x){
    auto [group,bits]=w.formats.at(name);
    auto& packed=w.at(name+".weight");
    auto& scales=w.at(name+".scales");
    auto& biases=w.at(name+".biases");
    int n=x.shape(0),inputs=x.shape(1),outputs=packed.shape(0);
    if(group!=64 || (bits!=4 && bits!=5 && bits!=6 && bits!=8) || (inputs%512 && !(inputs==256 && bits==4)) || outputs%4 ||
       x.dtype()!=mx::float16 || !x.flags().row_contiguous ||
       packed.dtype()!=mx::uint32 || packed.shape()!=mx::Shape{outputs,inputs*bits/32} ||
       scales.dtype()!=mx::float16 || biases.dtype()!=mx::float16 ||
       scales.shape()!=mx::Shape{outputs,inputs/64} || biases.shape()!=scales.shape())
        throw invalid_argument("Unexpected decode affine projection "+name);
    static thread_local map<array<int,3>,array<shared_ptr<Plan>,4>> projections;
    auto& plans=projections[{inputs,outputs,bits}];
    if(!plans[0]){
        Library lib("#include <metal_stdlib>\n"+hc::projection_math+affine_source(inputs,outputs,bits));
        auto kernel=lib.pipeline("affine_rows");
        for(size_t rows=1;rows<=4;rows++){
            plans[rows-1]=make_shared<Plan>(vector<Dispatch>{
                {kernel,{size_t((outputs+7)/8),rows,1},{64,1,1},{in(0),in(1),in(2),in(3),out(0)}}
            },initializer_list<size_t>{});
        }
    }
    return A({n,outputs},mx::float16,plans.at(n-1),{x,packed,scales,biases});
}
}
