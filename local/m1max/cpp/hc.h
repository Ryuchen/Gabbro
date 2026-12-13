#pragma once
#include "weights.h"

namespace hc {
inline const string math=R"msl(
inline half hc_gate(half x){
    float e=1.f/(1.f+metal::precise::exp(abs(float(x))));
    return half(x<0?e:1.f-e);
}
)msl";

inline A activate(const A& down){
    static auto run=mx::fast::metal_kernel("m1_hc_activate",{"down"},{"activated"},R"msl(
        uint i=thread_position_in_grid.x;
        half x=down[i]*half(.25f);
        activated[i]=x*hc_gate(x);
    )msl",math);
    return run({down},{down.shape()},{mx::float16},{int(down.size()),1,1},{256,1,1},{},nullopt,false,{})[0];
}

inline pair<A,A> combine(const A& x,const A& up,const A& inject){
    static auto run=mx::fast::metal_kernel("m1_hc_combine",{"x","up","injection"},{"mixed","scale"},R"msl(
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
    )msl",math);
    int n=x.shape(0);
    auto result=run({x,up,inject},{{n,2048},{n,4,1}},{mx::float16,mx::float16},
                    {2048,n,1},{256,1,1},{},nullopt,false,{});
    return {result[0],result[1]};
}

inline A residual(const A& h,const A& branch,const A& scale){
    static auto run=mx::fast::metal_kernel("m1_hc_write",{"h","branch","scale"},{"out"},R"msl(
        uint i=thread_position_in_grid.x;
        uint b=(i/8192)*2048+i%2048;
        half delta=half(float(branch[b])*float(scale[i/2048]));
        out[i]=half(float(h[i])+float(delta));
    )msl");
    return run({h,branch,scale},{h.shape()},{mx::float16},{int(h.size()),1,1},{256,1,1},{},nullopt,false,{})[0];
}
}
