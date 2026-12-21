#pragma once
#include "prompt_gemm.h"

namespace native {
inline A lora(const A& x,const A& a,const A& b,const A& base){
    int k=x.shape(-1),m=x.size()/k,rank=a.shape(1),n=b.shape(1);
    auto valid_io=[&]{return x.dtype()==gbr::float16 && base.dtype()==gbr::float16 && b.dtype()==gbr::float32;};
    auto half_weight=[&]{return a.dtype()==gbr::float16;};
    auto bfloat_weight=[&]{return a.dtype()==gbr::bfloat16;};
    auto float_weight=[&]{return a.dtype()==gbr::float32;};
    auto invalid_type=[]{throw invalid_argument("Unexpected LoRA projection type");};
    using Kernels=array<NS::SharedPtr<MTL::ComputePipelineState>,6>;
    Kernels* pipes=nullptr;
    auto prepare=[&](unsigned weight,unsigned intermediate){
        static constexpr const char* types[]={"half","bfloat","float"};
        static thread_local Kernels kernels[size(types)];
        pipes=&kernels[weight];
        if((*pipes)[0]) return;
        Library lib(rattle::msl::lora(types[weight],types[intermediate],column_source));
        *pipes={lib.pipeline(rattle::msl::entry::lora_vector),lib.pipeline(rattle::msl::entry::lora_expand),
                lib.pipeline(rattle::msl::entry::lora_down),lib.pipeline(rattle::msl::entry::lora_up),
                lib.pipeline(rattle::msl::entry::lora_column),lib.pipeline(rattle::msl::entry::lora_scalar)};
    };
    vector<Dispatch> steps;
    vector<A> inputs{x,a,b,base};
    auto project=[&](int k,int n,int stage,int parts){
        auto dispatch=stage?program::lora_up:program::lora_down;
        auto project_tile=[&](unsigned index,size_t rows,size_t columns,size_t threads){
            return dispatch((*pipes)[index],rows,columns,threads);
        };
        auto step=[&]{
#include "rattle/lora_layout.inc"
        };
        steps.push_back(step());
        inputs.push_back(A({m,n,k,parts}));
    };
    auto result=[&](size_t bytes){
        auto plan=make_shared<Plan>(std::move(steps),vector<size_t>{0},bytes);
        return A(base.shape(),gbr::float16,plan,std::move(inputs));
    };
#include "rattle/lora_program.inc"
}
}
