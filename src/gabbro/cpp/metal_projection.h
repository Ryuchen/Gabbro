#pragma once
#include "rattle/decode.h"
#include "hc_decode.h"

namespace native {
inline A project(const Weights& w,const string& name,const A& x){
    auto [group,bits]=w.formats.at(name);
    auto& packed=w.at(name+".weight");
    auto& scales=w.at(name+".scales");
    auto& biases=w.at(name+".biases");
    int inputs=x.shape(1),outputs=packed.shape(0);
    if(group!=64 || (bits!=4 && bits!=5 && bits!=6 && bits!=8) || (inputs%512 && !(inputs==256 && (bits==4 || bits==8))) || outputs%4 ||
       x.dtype()!=gbr::float16 || !x.flags().row_contiguous ||
       packed.dtype()!=gbr::uint32 || packed.shape()!=gbr::Shape{outputs,inputs*bits/32} ||
       scales.dtype()!=gbr::float16 || biases.dtype()!=gbr::float16 ||
       scales.shape()!=gbr::Shape{outputs,inputs/64} || biases.shape()!=scales.shape())
        throw invalid_argument("Unexpected decode affine projection "+name);
    return affine_rows(x,packed,scales,biases,group,bits);
}

inline array<A,4> gdn_inputs8(const Weights& w,const string& prefix,const A& x){
    int n=x.shape(0);
    if(n<1 || n>4 || x.shape()!=gbr::Shape{n,2048} || x.dtype()!=gbr::float16 || !x.flags().row_contiguous)
        throw invalid_argument("Unexpected GDN decode input");
    static thread_local shared_ptr<Plan> plans[4];
    auto& plan=plans[n-1];
    if(!plan){
        auto [tile,columns,groups,rows]=affine_layout(2048,12352,8,64,n);
        Library lib("#include <metal_stdlib>\n"+hc::projection_math+
            "constant constexpr int TILE="+to_string(tile)+",columns="+to_string(columns)+R"msl(;
constant constexpr int INPUTS=2048,OUTPUTS=12352,GS=64,BITS=8,width=8;
inline void store_gdn(device half* qkv,device half* z,device half* a,device half* b,uint index,float value){
)msl"+rattle::gdn_projection+R"msl(
}
kernel void gdn_inputs8(device const half* x,
    device const uchar* weights,device const half* scales,device const half* biases,
    device half* qkv,device half* z,device half* a,device half* b,
    uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){
#define store_projection(i,v) store_gdn(qkv,z,a,b,i,v)
)msl"+rattle::affine_projection+R"msl(
}
)msl");
        plan=make_shared<Plan>(vector<Dispatch>{
            {lib.pipeline("gdn_inputs8"),{groups,rows,1},{64,1,1},
             {in(0),in(1),in(2),in(3),out(0),out(1),out(2),out(3)}}
        },initializer_list<size_t>{});
    }
    vector<A> inputs{x};
    for(string suffix:{".weight",".scales",".biases"})
        inputs.push_back(w.at(prefix+"in_proj_packed"+suffix));
    auto y=A::make_arrays({{n,8192},{n,4096},{n,32},{n,32}},vector<gbr::Dtype>(4,gbr::float16),plan,inputs);
    return {y[0],y[1],y[2],y[3]};
}
}
