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
    if(x.shape()!=gbr::Shape{1,2048} || x.dtype()!=gbr::float16 || !x.flags().row_contiguous)
        throw invalid_argument("Unexpected GDN decode input");
    static thread_local auto plan=[](){
        Library lib("#include <metal_stdlib>\n"+hc::projection_math+R"msl(
kernel void gdn_inputs8(device const half* x,
    device const uchar* weights,device const half* scales,device const half* biases,
    device half* qkv,device half* z,device half* a,device half* b,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){
)msl"+rattle::gdn_projection+R"msl(
}
)msl");
        vector<Binding> args;
        for(int i=0;i<4;i++) args.push_back(in(i));
        for(int i=0;i<4;i++) args.push_back(out(i));
        return make_shared<Plan>(vector<Dispatch>{{lib.pipeline("gdn_inputs8"),{12352/8,1,1},{64,1,1},args}},
                                 initializer_list<size_t>{});
    }();
    vector<A> inputs{x};
    for(string suffix:{".weight",".scales",".biases"})
        inputs.push_back(w.at(prefix+"in_proj_packed"+suffix));
    auto y=A::make_arrays({{1,8192},{1,4096},{1,32},{1,32}},vector<gbr::Dtype>(4,gbr::float16),plan,inputs);
    return {y[0],y[1],y[2],y[3]};
}
}
