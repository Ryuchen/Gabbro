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
}
