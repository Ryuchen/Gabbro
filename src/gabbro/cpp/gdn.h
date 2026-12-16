#pragma once
#include "metal_plan.h"

// FP16 Qwen4 GDN. Each SIMD group owns one head and four channels per lane.
// Adjacent groups share convolution rows (r8) or gated norm heads (h16).
inline const string gdn_conv_body=R"metal(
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
    )metal";
inline vector<A> gdn_inputs(const A& qkv,const A& previous,const A& conv){
    using namespace native;
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void prepare_prompt(device const half* qkv,device const half* previous,device const half* conv,
        device const int& length,device half* q,device half* k,device half* v,device half* history,
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]){
        if(thread_position_in_grid.y>=uint(length)) return;
    )msl"+gdn_conv_body+"}").pipeline("prepare_prompt");
    int n=qkv.shape(0);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,size_t((n+7)/8),64},{32,8,1},{in(0),in(1),in(2),in(3),out(0),out(1),out(2),out(3)}}
    },initializer_list<size_t>{});
    return A::make_arrays({{1,n,16,128},{1,n,16,128},{1,n,32,128},{3,8192}},
        vector<gbr::Dtype>(4,gbr::float16),plan,{gbr::contiguous(qkv),gbr::contiguous(previous),conv,A(n)});
}

inline const string gdn_gate_body=R"metal(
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
    )metal";
inline A gdn_output(const A& y,const A& z,const A& weight){
    using namespace native;
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void gate_prompt(device const half* y,device const half* z,device const half* weight,
        device half* out,uint3 thread_position_in_grid [[thread_position_in_grid]],
        uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]){
    )msl"+gdn_gate_body+"}").pipeline("gate_prompt");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,2,size_t(z.shape(0))},{32,16,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(z.shape(),gbr::float16,plan,{gbr::contiguous(y),gbr::contiguous(z),weight});
}

// Keep four consecutive key components per SIMD lane. Changing the reduction
// order changes FP32 state even when all projections agree in FP16.
inline const string gdn_update_body=R"metal(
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
    )metal";
inline vector<A> gdn_update(const A& q,const A& k,const A& v,const A& decay,const A& beta,
                            const A& state,vector<A>* checkpoints=nullptr){
    using namespace native;
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void update_rows(device const half* q,device const half* k,device const half* v,
        device const float* decay,device const half* beta,device const float* initial,
        device const int& n,device const int& SAVE,device half* y,device float* states,
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
    )msl"+gdn_update_body+"}").pipeline("update_rows");
    int n=q.shape(1);
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,32,32},{32,4,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),in(7),out(0),out(1)}}
    },initializer_list<size_t>{});
    auto result=A::make_arrays({v.shape(),{checkpoints?n:1,32,128,128}},{v.dtype(),state.dtype()},plan,
        {gbr::contiguous(q),gbr::contiguous(k),gbr::contiguous(v),gbr::contiguous(decay),gbr::contiguous(beta),
         gbr::contiguous(state),A(n),A(int(checkpoints!=nullptr))});
    if(checkpoints){
        auto states=gbr::split(result[1],n,0);
        checkpoints->assign(states.begin(),states.end()-1);
        result[1]=states.back();
    }
    return result;
}

namespace native {
inline vector<A> activations(const A& log_a,const A& a,const A& bias,const A& b){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=a.shape(0);
    shared_ptr<Plan> prompt;
    auto& plan=n<=4?plans.at(n-1):prompt;
    if(!plan){
        static auto gate=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void gdn_activation(device const half* log_a,device const half* a,
            device const half* bias,device const half* b,device float* decay,
            device half* beta,uint3 pos [[thread_position_in_grid]]){
            uint i=pos.y*32+pos.x;
            uint head=i%32;
            half x=a[i]+bias[head];
            float e=exp(-abs(x)),sum=1.f+e;
            float correction=sum==1.f?e:e*(log(sum)/(sum-1.f));
            half softplus=float(max(x,half(0)))+correction;
            decay[i]=precise::exp(-precise::exp(float(log_a[head]))*float(softplus));
            auto t=1/(1+precise::exp(abs(b[i])));
            beta[i]=b[i]<0?t:1-t;
        })msl").pipeline("gdn_activation");
        plan=make_shared<Plan>(vector<Dispatch>{
            {gate,{1,size_t(n),1},{32,1,1},{in(0),in(1),in(2),in(3),out(0),out(1)}}
        },initializer_list<size_t>{});
    }
    return A::make_arrays({a.shape(),b.shape()},{gbr::float32,gbr::float16},plan,{log_a,a,bias,b});
}

inline A accepted_history(const A& previous,const A& qkv,int keep){
    if(keep>=3) return rows(qkv,keep-3,keep);
    static auto kernel=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void accepted_history(device const half4* previous,device const half4* qkv,
            device const uint& keep,device half4* history,uint i [[thread_position_in_grid]]){
            uint src=i+keep*2048;
            history[i]=src<6144?previous[src]:qkv[src-6144];
        })msl").pipeline("accepted_history");
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{24,1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A({3,8192},gbr::float16,plan,{previous,qkv,A(keep)});
}

inline vector<A> recurrent(const A& qkv,const A& previous,const A& conv,const A& decay,
                           const A& beta,const A& initial,const A& z,const A& weight){
    int n=qkv.shape(0);
    static thread_local shared_ptr<Plan> plans[4];
    auto& plan=plans[n-1];
    if(!plan){
        Library lib("#include <metal_stdlib>\nusing namespace metal;\nconstant constexpr int n="+to_string(n)+R"msl(;
        kernel void prepare(device const half* qkv,device const half* previous,device const half* conv,
            device half* q,device half* k,device half* v,device half* history,
            uint3 thread_position_in_grid [[thread_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]){
            constexpr int length=n;
        )msl"+gdn_conv_body+R"msl(
        }
        kernel void update_state(device const half* q,device const half* k,device const half* v,
            device const float* decay,device const half* beta,device const float* initial,
            device half* y,device float* states,uint3 thread_position_in_grid [[thread_position_in_grid]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
            constexpr bool SAVE=n>1;
        )msl"+gdn_update_body+R"msl(
        }
        kernel void gate_output(device const half* y,device const half* z,device const half* weight,
            device half* out,uint3 thread_position_in_grid [[thread_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]){
        )msl"+gdn_gate_body+"}");
        size_t rows=n;
        plan=make_shared<Plan>(vector<Dispatch>{
            {lib.pipeline("prepare"),{1,1,64},{32,rows,1},{in(0),in(1),in(2),tmp(0),tmp(1),tmp(2),out(0)}},
            {lib.pipeline("update_state"),{1,32,32},{32,4,1},{tmp(0),tmp(1),tmp(2),in(3),in(4),in(5),tmp(3),out(1)}},
            {lib.pipeline("gate_output"),{1,2,rows},{32,16,1},{tmp(3),in(6),in(7),out(2)}}
        },initializer_list<size_t>{rows*4096,rows*4096,rows*8192,rows*8192});
    }
    return A::make_arrays({{3,8192},{n,32,128,128},z.shape()},
        {gbr::float16,gbr::float32,gbr::float16},plan,{qkv,previous,conv,decay,beta,initial,z,weight});
}
}
