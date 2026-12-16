#pragma once
#include "weights.h"
#include "metal_plan.h"

namespace hc {
inline const string math=R"msl(
inline half hc_gate(half x){
    float e=1.f/(1.f+metal::precise::exp(abs(float(x))));
    return half(x<0?e:1.f-e);
}
)msl";

// Match MLX's 2048-wide FP32 reduction tree before rounding once to half.
inline const string grouped_body=R"metal(
        uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
        uint start=row*2048,base=lane*STEP;
        float sum=0.f;
        for(uint j=0;j<STEP;j++){
            float a=float(x[start+base+j]);
            sum+=a*a;
        }
        threadgroup float tmp[32];
        sum=simd_sum(sum);
        if(lane%32==0) tmp[lane/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<32){
            float total=simd_sum(lane<N/32?tmp[lane]:0.f);
            if(!lane) tmp[0]=metal::precise::rsqrt(total/2048.f+1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<STEP;j++){
            uint col=base+j;
            out[start+col]=half((float(x[start+col])*tmp[0])*scale[(row%4)*2048+col]);
        }
    )metal";
inline const string activate_body=R"msl(
        uint i=thread_position_in_grid.x;
        half x=down[i]*half(.25f);
        activated[i]=x*hc_gate(x);
    )msl";
inline const string combine_body=R"msl(
        uint col=thread_position_in_grid.x,row=thread_position_in_grid.y;
        half sum=0;
        for(uint s=0;s<4;s++){
            uint pos=row*8192+s*2048+col;
            half product=half(float(hc_gate(up[pos]))*float(x[pos]));
            sum=half(float(sum)+float(product));
        }
        mixed[row*2048+col]=sum*half(.25f);
    )msl";
inline const string injection_body=R"msl(
        if(col<4){
            uint i=row*4+col;
            scale[i]=half(2)*hc_gate(injection[i]*half(.25f));
        }
    )msl";
inline native::Library& kernels(){
    static native::Library lib("#include <metal_stdlib>\nusing namespace metal;\n"+hc::math+R"msl(
    kernel void hc_group(device const half* x,device const float* scale,device half* out,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
        constexpr uint STEP=4,N=512;
    )msl"+hc::grouped_body+R"msl(
    }
    kernel void hc_group_float(device const float* x,device const float* scale,device half* out,
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
        constexpr uint STEP=4,N=512;
    )msl"+hc::grouped_body+R"msl(
    }
    kernel void hc_activate(device const half* down,device half* activated,
        uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::activate_body+R"msl(
    }
    kernel void hc_mix(device const half* x,device const half* up,device const half* injection,
        device half* mixed,device half* scale,uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::combine_body+hc::injection_body+R"msl(
    }
    kernel void hc_final(device const half* x,device const half* up,device half* mixed,
        uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::combine_body+"}");
    return lib;
}

inline A grouped_norm(const A& x,const A& scale){
    static auto group=kernels().pipeline("hc_group");
    static auto wide=kernels().pipeline("hc_group_float");
    int n=int(x.size()/8192);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {x.dtype()==mx::float16?group:wide,{1,size_t(4*n),1},{512,1,1},{native::in(0),native::in(1),native::out(0)}}
    },initializer_list<size_t>{});
    return A({n,4,2048},mx::float16,plan,{mx::contiguous(x.dtype()==mx::float16?x:fp32(x)),scale});
}

inline A activate(const A& down){
    static auto act=kernels().pipeline("hc_activate");
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {act,{down.size()/256,1,1},{256,1,1},{native::in(0),native::out(0)}}
    },initializer_list<size_t>{});
    return A(down.shape(),mx::float16,plan,{mx::contiguous(down)});
}

inline A final_mix(const A& x,const A& up){
    static auto mix=kernels().pipeline("hc_final");
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {mix,{8,size_t(n),1},{256,1,1},{native::in(0),native::in(1),native::out(0)}}
    },initializer_list<size_t>{});
    return A({n,2048},mx::float16,plan,{mx::contiguous(x),mx::contiguous(up)});
}

inline pair<A,A> combine(const A& x,const A& up,const A& inject){
    static auto mix=kernels().pipeline("hc_mix");
    int n=x.shape(0);
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {mix,{8,size_t(n),1},{256,1,1},{native::in(0),native::in(1),native::in(2),native::out(0),native::out(1)}}
    },initializer_list<size_t>{});
    auto result=A::make_arrays({{n,2048},{n,4,1}},{mx::float16,mx::float16},plan,
                               {mx::contiguous(x),mx::contiguous(up),mx::contiguous(inject)});
    return {result[0],result[1]};
}

inline const string residual_body=R"msl(
        uint i=thread_position_in_grid.x;
        uint b=(i/8192)*2048+i%2048;
        half delta=half(float(branch[b])*float(scale[i/2048]));
        out[i]=half(float(h[i])+float(delta));
    )msl";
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
    )msl"+hc::residual_body+"}").pipeline("hc_chunk");
    vector<A> inputs{mx::contiguous(h),mx::contiguous(scale)};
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
    return A(h.shape(),mx::float16,plan,std::move(inputs));
}

inline A residual(const A& h,const A& branch,const A& scale){
    static thread_local auto pipeline=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void hc_residual(device const half* h,device const half* branch,
            device const half* scale,device half* out,uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::residual_body+"}").pipeline("hc_residual");
    static thread_local array<shared_ptr<Plan>,4> plans;
    shared_ptr<Plan> prompt;
    auto& plan=h.shape(0)<=4?plans.at(h.shape(0)-1):prompt;
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {pipeline,{h.size()/256,1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(h.shape(),mx::float16,plan,{h,branch,scale});
}
}
