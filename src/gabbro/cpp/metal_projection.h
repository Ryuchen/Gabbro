#pragma once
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
    device const uchar* qw,device const half* qs,device const half* qb,
    device const uchar* zw,device const half* zs,device const half* zb,
    device const uchar* aw,device const half* ascale,device const half* ab,
    device const uchar* bw,device const half* bs,device const half* bb,
    device half* qkv,device half* z,device half* a,device half* b,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){
    uint base=(group*2+simd)*4;
    auto weights=qw;
    auto scales=qs;
    auto biases=qb;
    auto dst=qkv;
    if(base>=12320){base-=12320;weights=bw;scales=bs;biases=bb;dst=b;}
    else if(base>=12288){base-=12288;weights=aw;scales=ascale;biases=ab;dst=a;}
    else if(base>=8192){base-=8192;weights=zw;scales=zs;biases=zb;dst=z;}
    float acc[4]={};
    for(uint k=lane*8;k<2048;k+=256){
        float v[8];
        float sum=hc_load_vector<half,8,8>(x+k,v);
        for(uint i=0;i<4;i++){
            uint g=(base+i)*32+k/64;
            acc[i]+=hc_qdot<8,8>(weights+(base+i)*2048+k,v,scales[g],biases[g],sum);
        }
    }
    for(uint i=0;i<4;i++){
        float value=simd_sum(acc[i]);
        if(!lane) dst[base+i]=half(value);
    }
}
)msl");
        vector<Binding> args;
        for(int i=0;i<13;i++) args.push_back(in(i));
        for(int i=0;i<4;i++) args.push_back(out(i));
        return make_shared<Plan>(vector<Dispatch>{{lib.pipeline("gdn_inputs8"),{12352/8,1,1},{64,1,1},args}},
                                 initializer_list<size_t>{});
    }();
    vector<A> inputs{x};
    for(string key:{"qkv","z","a","b"})
        for(string suffix:{".weight",".scales",".biases"})
            inputs.push_back(w.at(prefix+"in_proj_"+key+suffix));
    auto y=A::make_arrays({{1,8192},{1,4096},{1,32},{1,32}},vector<gbr::Dtype>(4,gbr::float16),plan,inputs);
    return {y[0],y[1],y[2],y[3]};
}
}
