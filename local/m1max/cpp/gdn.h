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

// One SIMD group per value channel. Materialize only the legal rollback
// boundaries separately so a fully accepted window retains just the final state.
inline vector<A> gdn_verify(const A& q,const A& k,const A& v,const A& decay,const A& beta,const A& state){
    static auto run=mx::fast::metal_kernel("m1_verify_delta",
        {"q","k","v","decay","beta","state"},{"y","final_state","boundaries"},R"metal(
        uint head=thread_position_in_grid.z, channel=thread_position_in_grid.y;
        uint lane=thread_position_in_threadgroup.x;
        uint cell=(head*128+channel)*128+4*lane;
        float h[4];
        for(uint i=0;i<4;i++) h[i]=state[cell+i];
        for(uint t=0;t<STEPS;t++){
            uint base=(t*16+head/2)*128+lane*4;
            uint gate=t*32+head, pos=gate*128+channel;
            float dot=0.f;
            for(uint i=0;i<4;i++){
                h[i]*=float(decay[gate]);
                dot+=h[i]*float(k[base+i]);
            }
            float correction=(float(v[pos])-simd_sum(dot))*float(beta[gate]);
            float out=0.f;
            for(uint i=0;i<4;i++){
                h[i]+=float(k[base+i])*correction;
                out+=h[i]*float(q[base+i]);
                if(t+1==STEPS) final_state[cell+i]=h[i];
                else boundaries[t*524288+cell+i]=h[i];
            }
            out=simd_sum(out);
            if(lane==0) y[pos]=half(out);
        }
    )metal");
    int n=q.shape(1);
    return run({q,k,v,decay,beta,state},{v.shape(),state.shape(),{n-1,32,128,128}},
        {mx::float16,mx::float32,mx::float32},{32,128,32},{32,4,1},{{"STEPS",n}},nullopt,false,{});
}
