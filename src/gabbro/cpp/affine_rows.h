// SPDX-License-Identifier: Apache-2.0
// Projection arithmetic adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
#pragma once
#include "rattle/decode.h"
#include "metal_plan.h"

namespace native {
inline constexpr unsigned unbounded_rows=~0u;
inline bool affine_dimensions(const A& weight,const A& scales,const A& biases,int k,int group,int bits,bool decode){
    int n=weight.shape(0);
    auto packed_shape=[&](int columns){
        return weight.dtype()==gbr::uint32 && weight.shape()==gbr::Shape{n,columns};
    };
    auto parameter_shape=[&](int columns){
        return scales.shape()==gbr::Shape{n,columns} && biases.shape()==scales.shape() && biases.dtype()==scales.dtype();
    };
#include "rattle/affine_dimensions.inc"
}

inline bool projection_input(const A& x,const A& packed,const A& scales,const A& biases,
                             int k,int group,int bits,bool decode){
    bool half_input=x.dtype()==gbr::float16,contiguous=x.flags().row_contiguous,half_scale=scales.dtype()==gbr::float16;
    auto dimensions=[&]{return affine_dimensions(packed,scales,biases,k,group,bits,decode);};
#include "rattle/projection_input.inc"
}

struct AffineLayout {
    int tile,columns;
    size_t groups,rows;
};
inline AffineLayout affine_layout(int inputs,int outputs,int bits,int group,int n){
    auto schedule=[](int tile,int cols,size_t groups,size_t rows){return AffineLayout{tile,cols,groups,rows};};
#include "rattle/affine_layout.inc"
}

enum class AffineStore { Plain, Activate, Pair };
inline Dispatch affine_dispatch(int inputs,int outputs,int bits,int group,int n,decltype(program::affine)* dispatch,
                                AffineStore store=AffineStore::Plain){
    auto [tile,columns,groups,rows]=affine_layout(inputs,outputs,bits,group,n);
    static thread_local map<array<int,7>,NS::SharedPtr<MTL::ComputePipelineState>> kernels;
    auto& kernel=kernels[{inputs,outputs,bits,group,tile,int(store),n}];
    if(!kernel){
        Library lib(rattle::msl::affine_rows(store!=AffineStore::Plain,program::activation,
                    store==AffineStore::Pair,false,false,rattle::msl::projection_math,inputs,outputs,group,bits,tile,columns,n));
        kernel=lib.pipeline(rattle::msl::entry::affine_rows);
    }
    return dispatch(kernel,rows,groups);
}

inline A affine_rows(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits,bool activate=false){
    int inputs=x.shape(-1),outputs=packed.shape(0),n=x.size()/inputs;
    static thread_local map<array<int,5>,array<shared_ptr<Plan>,13>> projections;
    auto& plans=projections[{inputs,outputs,bits,group,activate}];
    auto plan=row_program(plans,n,[&]{
        return affine_dispatch(inputs,outputs,bits,group,n,program::affine,
                               activate?AffineStore::Activate:AffineStore::Plain);
    });
    auto shape=x.shape();
    shape.back()=outputs;
    return A(shape,gbr::float16,plan,{x,packed,scales,biases});
}
}
