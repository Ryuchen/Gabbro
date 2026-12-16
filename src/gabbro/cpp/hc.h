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
inline A grouped_norm(const A& x,const A& scale){
    static auto run=mx::fast::metal_kernel("m1_group_norm",{"x","scale"},{"out"},grouped_body);
    constexpr int threads=512,step=4;
    int n=int(x.size()/2048);
    return run({x,scale},{{n/4,4,2048}},{mx::float16},{threads,n,1},{threads,1,1},
               {{"N",threads},{"STEP",step}},nullopt,false,{})[0];
}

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
        if(col<4){
            uint i=row*4+col;
            scale[i]=half(2)*hc_gate(injection[i]*half(.25f));
        }
    )msl";
inline A activate(const A& down){
    static auto run=mx::fast::metal_kernel("m1_hc_activate",{"down"},{"activated"},activate_body,math);
    return run({down},{down.shape()},{mx::float16},{int(down.size()),1,1},{256,1,1},{},nullopt,false,{})[0];
}

inline pair<A,A> combine(const A& x,const A& up,const A& inject){
    static auto run=mx::fast::metal_kernel("m1_hc_combine",{"x","up","injection"},{"mixed","scale"},combine_body,math);
    int n=x.shape(0);
    auto result=run({x,up,inject},{{n,2048},{n,4,1}},{mx::float16,mx::float16},
                    {2048,n,1},{256,1,1},{},nullopt,false,{});
    return {result[0],result[1]};
}

inline const string residual_body=R"msl(
        uint i=thread_position_in_grid.x;
        uint b=(i/8192)*2048+i%2048;
        half delta=half(float(branch[b])*float(scale[i/2048]));
        out[i]=half(float(h[i])+float(delta));
    )msl";
inline A residual(const A& h,const A& branch,const A& scale){
    static auto run=mx::fast::metal_kernel("m1_hc_write",{"h","branch","scale"},{"out"},residual_body);
    return run({h,branch,scale},{h.shape()},{mx::float16},{int(h.size()),1,1},{256,1,1},{},nullopt,false,{})[0];
}
}

namespace native {
inline A residual(const A& h,const A& branch,const A& scale){
    static thread_local auto pipeline=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void hc_residual(device const half* h,device const half* branch,
            device const half* scale,device half* out,uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+hc::residual_body+"}").pipeline("hc_residual");
    static thread_local array<shared_ptr<Plan>,4> plans;
    auto& plan=plans.at(h.shape(0)-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {pipeline,{h.size()/256,1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(h.shape(),mx::float16,plan,{h,branch,scale});
}
}
