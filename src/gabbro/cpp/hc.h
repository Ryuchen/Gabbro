#pragma once
#include "rattle/decode.h"
#include "weights.h"
#include "metal_plan.h"

namespace hc {
// Match MLX's 2048-wide FP32 reduction tree before rounding once to half.
inline const string grouped_body=R"msl(
        uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
        constexpr uint width=2048,threads=512;
        uint scale_base=row%4*width,output_row=row;
    )msl"+string(rattle::rms_rows);
inline native::Library& kernels(){
    static native::Library lib(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void hc_group(device const half* x,device const float* scale,device half* out,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
    )msl"+hc::grouped_body+R"msl(
    }
    kernel void hc_group_float(device const float* x,device const float* scale,device half* out,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
    )msl"+hc::grouped_body+R"msl(
    }
    )msl");
    return lib;
}

inline A grouped_norm(const A& x,const A& scale){
    static auto group=kernels().pipeline("hc_group");
    static auto wide=kernels().pipeline("hc_group_float");
    int n=int(x.size()/8192);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {x.dtype()==gbr::float16?group:wide,{1,size_t(4*n),1},{512,1,1},{native::in(0),native::in(1),native::out(0)}}
    },initializer_list<size_t>{});
    return A({n,4,2048},gbr::float16,plan,{x.dtype()==gbr::float16?x:fp32(x),scale});
}

inline A final_mix(const A& x,const A& up){
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_final(n)
    },initializer_list<size_t>{});
    return A({n,2048},gbr::float16,plan,{gbr::contiguous(x),gbr::contiguous(up)});
}

inline pair<A,A> combine(const A& x,const A& up,const A& inject){
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_mix(n)
    },initializer_list<size_t>{});
    auto result=A::make_arrays({{n,2048},{n,4,1}},{gbr::float16,gbr::float16},plan,
                               {gbr::contiguous(x),gbr::contiguous(up),inject});
    return {result[0],result[1]};
}

}

namespace native {
inline A chunk_residual(const A& h,const vector<A>& parts,const A& scale){
    static auto pipeline=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void hc_chunk(device const half* h,device const half* branch,
            device const half* scale,device const uint& start,device half* out,
            uint3 thread_position_in_grid [[thread_position_in_grid]]){
            h+=start*8192;
            scale+=start*4;
            out+=start*8192;
    )msl"+string(rattle::hc_residual)+"}").pipeline("hc_chunk");
    vector<A> inputs{gbr::contiguous(h),scale};
    vector<Dispatch> steps;
    int start=0;
    for(const auto& part:parts){
        size_t index=inputs.size();
        inputs.push_back(part);
        inputs.emplace_back(start);
        steps.push_back({pipeline,{size_t(part.shape(0))*32,1,1},{256,1,1},
                         {in(0),in(index),in(1),in(index+1),out(0)}});
        start+=part.shape(0);
    }
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A(h.shape(),gbr::float16,plan,std::move(inputs));
}

inline A residual(const A& h,const A& branch,const A& scale){
    static thread_local array<shared_ptr<Plan>,4> plans;
    shared_ptr<Plan> prompt;
    auto& plan=h.shape(0)<=4?plans.at(h.shape(0)-1):prompt;
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        program::hc_residual(h.size()/8192)
    },initializer_list<size_t>{});
    return A(h.shape(),gbr::float16,plan,{h,branch,scale});
}
}
