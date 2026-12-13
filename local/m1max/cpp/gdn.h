#pragma once
#include "base.h"

// FP16 Qwen4 GDN. Each SIMD group owns one head and four channels per lane.
// Adjacent groups share convolution rows (r8) or gated norm heads (h16).
inline vector<A> gdn_inputs(const A& qkv,const A& previous,const A& conv){
    static auto run=mx::fast::metal_kernel("m1_prework_r8",
        {"qkv","previous","conv","length"},{"q","k","v","history"},R"metal(
        uint row=thread_position_in_grid.y;
        uint head=thread_position_in_grid.z;
        uint lane=thread_position_in_threadgroup.x;
        uint column=head*128+lane*4;
        half x[4];
        half partial=0;
        for(uint i=0;i<4;i++){
            uint c=column+i;
            float acc=0;
            for(uint j=0;j<4;j++){
                uint t=row+j;
                half input=t<3?previous[t*8192+c]:qkv[(t-3)*8192+c];
                acc+=float(input)*float(conv[c*4+j]);
            }
            half val=half(acc);
            float e=1.f/(1.f+metal::precise::exp(abs(float(val))));
            x[i]=val*half(val<0?e:1.f-e);
            half square=half(float(x[i])*float(x[i]));
            partial=half(float(partial)+float(square));
            if(row==0 && length<3){
                for(int t=0;t<3-length;t++) history[t*8192+c]=previous[(t+length)*8192+c];
            }
            if(row+3>=uint(length)) history[(row+3-length)*8192+c]=qkv[row*8192+c];
        }
        if(head<32){
            half inv=half(metal::precise::rsqrt(float(half(simd_sum(partial)+half(1.e-6f)))));
            for(uint i=0;i<4;i++){
                uint index=row*2048+(column%2048)+i;
                half normalized=x[i]*inv;
                if(head<16) q[index]=normalized*half(0.08838834764831845f);
                else k[index]=normalized;
            }
        }else{
            for(uint i=0;i<4;i++) v[row*4096+column-4096+i]=x[i];
        }
    )metal");
    int n=qkv.shape(0);
    return run({qkv,previous,conv,A(n)},{{1,n,16,128},{1,n,16,128},{1,n,32,128},{3,8192}},
               vector<mx::Dtype>(4,mx::float16),{32,n,64},{32,min(n,8),1},{},nullopt,false,{});
}

inline A gdn_output(const A& y,const A& z,const A& weight){
    static auto run=mx::fast::metal_kernel("m1_gate_h16",{"y","z","weight"},{"out"},R"metal(
        uint base=(thread_position_in_grid.z*32+thread_position_in_grid.y)*128;
        uint lane=thread_position_in_threadgroup.x;
        float sum=0;
        for(uint i=0;i<4;i++){
            float v=float(y[base+4*lane+i]);
            sum+=v*v;
        }
        float inv=metal::precise::rsqrt(simd_sum(sum)/128.f+1.e-6f);
        for(uint i=0;i<4;i++){
            uint c=lane*4+i;
            half norm=half(float(y[base+c])*inv)*weight[c];
            float gate=float(z[base+c]);
            float e=1.f/(1.f+metal::precise::exp(abs(gate)));
            out[base+c]=half(float(norm)*(gate<0?e:1.f-e));
        }
    )metal");
    return run({y,z,weight},{z.shape()},{mx::float16},{32,32,z.shape(0)},
               {32,16,1},{},nullopt,false,{})[0];
}

// Use the same primitive as single-token decode. A standalone Metal
// recurrence can round differently after MLX has processed a long prompt.
inline vector<A> gdn_verify(const A& q,const A& k,const A& v,const A& decay,
                            const A& beta,A state,vector<A>& checkpoints){
    int n=q.shape(1);
    auto step=[](const A& t,int i){
        auto end=t.shape();
        mx::Shape start(end.size(),0);
        start[1]=i;
        end[1]=i+1;
        return mx::contiguous(mx::slice(t,start,end));
    };
    vector<A> outputs;
    auto g=mx::expand_dims(decay,0),b=mx::expand_dims(beta,0);
    for(int i=0;i<n;i++){
        auto result=mx::fast::gated_delta_update(step(q,i),step(k,i),step(v,i),
                                                step(g,i),step(b,i),state);
        state=result[1];
        outputs.push_back(result[0]);
        if(i+1<n) checkpoints.push_back(state);
    }
    return {mx::concatenate(outputs,1),state};
}
