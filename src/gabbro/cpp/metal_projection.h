#pragma once
#include "rattle/decode.h"
#include "hc_decode.h"

namespace native {
inline A project(const Weights& w,const string& name,const A& x){
    auto [group,bits]=w.formats.at(name);
    auto& packed=w.at(name+".weight");
    auto& scales=w.at(name+".scales");
    auto& biases=w.at(name+".biases");
    if(!projection_input(x,packed,scales,biases,x.shape(1),group,bits,true))
        throw invalid_argument("Unexpected decode affine projection "+name);
    return affine_rows(x,packed,scales,biases,group,bits);
}

inline array<A,4> gdn_inputs8(const Weights& w,const string& prefix,const A& x){
    int n=x.shape(0);
    auto valid_input=[&](int width){
        return x.shape()==gbr::Shape{n,width} && x.dtype()==gbr::float16 && x.flags().row_contiguous;
    };
    auto invalid_input=[]{throw invalid_argument("Unexpected GDN decode input");};
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows> plans;
    shared_ptr<Plan>* plan=nullptr;
    auto select_plan=[&](unsigned slot){plan=&plans.at(slot);return bool(*plan);};
    auto prepare=[&](int input,int output,int bits,int group){
        auto [tile,columns,groups,rows]=affine_layout(input,output,bits,group,n);
        Library lib(rattle::msl::gdn_inputs8(rattle::msl::projection_math,tile,columns,n));
        *plan=make_shared<Plan>(vector<Dispatch>{
            program::gdn_inputs8(lib.pipeline(rattle::msl::entry::gdn_inputs8),rows,groups)
        },initializer_list<size_t>{});
    };
    auto project=[&](int qkv,int z,int a,int b){
        vector<A> inputs{x};
        w.bind_affine(inputs,{prefix+rattle::model::packed_gdn});
        auto y=A::make_arrays({{n,qkv},{n,z},{n,a},{n,b}},vector<gbr::Dtype>(4,gbr::float16),*plan,inputs);
        return array<A,4>{y[0],y[1],y[2],y[3]};
    };
#include "rattle/gdn_bundle.inc"
}
}
