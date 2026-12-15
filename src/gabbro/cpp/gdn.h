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

// Keep four consecutive key components per SIMD lane. Changing the reduction
// order changes FP32 state even when all projections agree in FP16.
inline vector<A> gdn_update(const A& q,const A& k,const A& v,const A& decay,const A& beta,
                            const A& state,vector<A>* checkpoints=nullptr){
    static auto run=mx::fast::metal_kernel("m1_gdn_update",
        {"q","k","v","decay","beta","initial","n"},{"y","states"},R"metal(
        uint head=thread_position_in_grid.z,channel=thread_position_in_grid.y;
        uint lane=thread_index_in_simdgroup;
        uint base=(128*head+channel)*128+4*lane;
        float s[4];
        for(int j=0;j<4;j++) s[j]=initial[base+j];
        for(int t=0;t<n;t++){
            uint h=t*32+head,value=h*128+channel,key=(h/2)*128+lane*4;
            float dot=0;
            for(int j=0;j<4;j++){
                s[j]*=decay[h];
                dot+=s[j]*k[key+j];
            }
            float delta=(v[value]-simd_sum(dot))*beta[h];
            float out=0;
            for(int j=0;j<4;j++){
                s[j]+=delta*k[key+j];
                out+=s[j]*q[key+j];
                if(SAVE) states[t*32*128*128+base+j]=s[j];
            }
            out=simd_sum(out);
            if(!lane) y[value]=half(out);
        }
        if(!SAVE) for(int j=0;j<4;j++) states[base+j]=s[j];
    )metal");
    int n=q.shape(1);
    auto result=run({q,k,v,decay,beta,state,A(n)},{v.shape(),{checkpoints?n:1,32,128,128}},
        {v.dtype(),state.dtype()},{32,128,32},{32,4,1},{{"SAVE",int(checkpoints!=nullptr)}},nullopt,false,{});
    if(checkpoints){
        auto states=mx::split(result[1],n,0);
        checkpoints->assign(states.begin(),states.end()-1);
        result[1]=states.back();
    }
    return result;
}
