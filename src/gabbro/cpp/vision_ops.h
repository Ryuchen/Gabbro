#pragma once
#include "metal_plan.h"
#include <bit>

namespace native {
inline const Library& vision_library(){
    static const Library lib(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    #pragma clang fp contract(off)
    kernel void visual_norm(device const half* x,device const half* w,device const half* b,device half* y,
        uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
        // Match the two centered reductions, including the padded final SIMD group.
        threadgroup float sums[5];
        uint pos=row*1152+t*8;
        float values[8],mean=0;
        for(uint i=0;i<8;i++){
            values[i]=t<144?float(x[pos+i]):0.f;
            mean+=values[i];
        }
        for(uint pass=0;pass<2;pass++){
            float partial=pass?0.f:mean;
            if(pass && t<144){
                for(uint i=0;i<8;i++){
                    values[i]-=mean;
                    partial=fma(values[i],values[i],partial);
                }
            }
            partial=simd_sum(partial);
            if(t%32==0) sums[t/32]=partial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total=simd_sum(t%32<5?sums[t%32]:0.f)/1152.f;
            if(!pass) mean=total;
            else if(t<144){
                float scale=precise::rsqrt(total+1e-6f);
                for(uint i=0;i<8;i++){
                    uint j=t*8+i;
                    y[pos+i]=fma(half(values[i]*scale),w[j],b[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    kernel void visual_activation(device const half* x,device const half* b,device half* y,
        uint2 pos [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
        uint j=pos.x*16+t,i=pos.y*4304+j;
        float v=float(x[i]+b[j]);
        y[i]=half(v*.5f*(1.f+precise::tanh(.79788456f*v*(1.f+.044715f*v*v))));
    }
    kernel void visual_bias(device const half* x,device const half* b,device half* y,
        uint2 pos [[thread_position_in_grid]],uint2 size [[threads_per_grid]]){
        uint i=pos.y*size.x+pos.x;
        y[i]=x[i]+b[pos.x];
    }
    kernel void visual_residual(device const half* x,device const half* b,device const half* prior,
        device half* y,uint2 pos [[thread_position_in_grid]],uint2 size [[threads_per_grid]]){
        uint i=pos.y*size.x+pos.x;
        y[i]=prior[i]+(x[i]+b[pos.x]);
    }
    kernel void visual_streams(device const half* x,constant int2& offsets,device half* y,
        uint2 pos [[thread_position_in_grid]]){
        half v=x[(offsets.x+pos.y)*2048+pos.x];
        for(uint k=0;k<4;k++) y[((offsets.y+pos.y)*4+k)*2048+pos.x]=v;
    }
    kernel void visual_merger(device const half* x,device const half* b,device const half* table,
        device half* y,uint i [[thread_position_in_grid]]){
        half v=x[i]+b[i%4608];
        y[i]=table[as_type<ushort>(v)];
    }
    kernel void visual_positions(device const half* x,device const half* bias,device const half* table,
        device const int4* corners,device const float4* coeff,device half* y,uint i [[thread_position_in_grid]]){
        uint row=i/1152,j=i%1152;
        float value=0;
        for(uint k=0;k<4;k++) value+=float(table[corners[row][k]*1152+j])*coeff[row][k];
        y[i]=(x[i]+bias[j])+half(value);
    }
    kernel void visual_heads(device const half* qkv,device const float* angle,device half* q,device half* k,
        device half* v,uint2 pos [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
        uint2 size [[threadgroups_per_grid]]){
        uint i=pos.x*3456+pos.y*72+t;
        uint j=(pos.y*size.x+pos.x)*72+t;
        float a=angle[pos.x*36+t],c=precise::cos(a),s=precise::sin(a);
        float l=qkv[i],r=qkv[i+36];
        q[j]=half(l*c-r*s);q[j+36]=half(r*c+l*s);
        l=qkv[i+1152];r=qkv[i+1152+36];
        k[j]=half(l*c-r*s);k[j+36]=half(r*c+l*s);
        v[j]=qkv[i+2304];v[j+36]=qkv[i+2304+36];
    }
    kernel void multimodal_rope(device const half* x,device const float* angle,device half* y,
        uint2 pos [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
        uint2 size [[threadgroups_per_grid]],uint2 width [[threads_per_threadgroup]]){
        uint i=(pos.y*size.x+pos.x)*width.x+t;
        if(t>=64){y[i]=x[i];return;}
        if(t>=32)return;
        float a=angle[pos.x*32+t],c=precise::cos(a),s=precise::sin(a),l=x[i],r=x[i+32];
        y[i]=half(l*c-r*s);y[i+32]=half(r*c+l*s);
    }
    )msl");
    return lib;
}

inline A visual_norm(const A& x,const A& weight,const A& bias){
    if(x.shape(1)!=1152 || weight.size()!=1152 || bias.size()!=1152 ||
       x.dtype()!=gbr::float16 || weight.dtype()!=gbr::float16 || bias.dtype()!=gbr::float16)
        throw invalid_argument("Unexpected vision norm layout");
    static auto kernel=vision_library().pipeline("visual_norm");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(0)),1,1},{160,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{x,weight,bias});
}

inline A visual_activation(const A& x,const A& bias){
    if(x.shape(1)!=4304 || bias.size()!=4304 || x.dtype()!=gbr::float16 || bias.dtype()!=gbr::float16)
        throw invalid_argument("Unexpected vision MLP layout");
    static auto kernel=vision_library().pipeline("visual_activation");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{4304/16,size_t(x.shape(0)),1},{16,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{x,bias});
}

inline A visual_bias(const A& x,const A& bias,const A* prior=nullptr){
    if(x.ndim()!=2 || x.shape(1)%128 || bias.size()!=size_t(x.shape(1)) ||
       x.dtype()!=gbr::float16 || bias.dtype()!=gbr::float16 ||
       (prior && (prior->shape()!=x.shape() || prior->dtype()!=x.dtype())))
        throw invalid_argument("Unexpected vision bias layout");
    static auto add=vision_library().pipeline("visual_bias");
    static auto residual=vision_library().pipeline("visual_residual");
    vector<A> inputs{x,bias};
    vector<Binding> args{in(0),in(1)};
    if(prior){
        inputs.push_back(*prior);
        args.push_back(in(2));
    }
    args.push_back(out(0));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {prior?residual:add,{bias.size()/128,size_t(x.shape(0)),1},{128,1,1},args}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,inputs);
}

// The merger uses erf GELU, unlike the transformer blocks. Generate one
// 128 KiB table for the entire half domain after the FP16 bias addition.
inline A visual_merger(const A& x,const A& bias){
    if(x.ndim()!=2 || x.shape(1)!=4608 || bias.size()!=4608 ||
       x.dtype()!=gbr::float16 || bias.dtype()!=gbr::float16)
        throw invalid_argument("Unexpected vision merger layout");
    static auto kernel=vision_library().pipeline("visual_merger");
    static const A table=[]{
        auto error_function=[](float x){
            float t=fabsf(x);
            if(t<=0.927734375f) return erff(x);
            if(t>=6.f) return copysignf(1.f,x);
            // Tail polynomial from MLX 0.32.5 erf.h (see NOTICE).
            float hi=fmaf(-1.72853470e-5f,t,3.83197126e-4f);
            float lo=fmaf(-3.88396438e-3f,t,2.42546219e-2f);
            float p=fmaf(hi,t*t,lo);
            for(float c:{-1.06777877e-1f,-6.34846687e-1f,-1.28717512e-1f,-t}) p=fmaf(p,t,c);
            // Preserve the two FP32 rounding steps near cancellation at -1.
            float scale=exp2f(roundf(p*1.44269504f));
            float base=scale-1.f,correction=(scale-base)-1.f;
            return copysignf(base+float(exp(double(p))-scale+correction),x);
        };
        vector<float> data(65536);
        for(unsigned i=0;i<data.size();i++){
            float v=bit_cast<_Float16>(uint16_t(i));
            data[i]=v*.5f*(1.f+error_function(v*.70710678f));
        }
        return A(data.begin(),{65536},gbr::float16);
    }();
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{x.size()/128,1,1},{128,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{x,bias,table});
}

inline A visual_positions(const A& x,const A& bias,const A& table,const A& corners,const A& coeff){
    if(x.shape(1)!=1152 || bias.size()!=1152 || table.shape()!=gbr::Shape{2304,1152} ||
       x.dtype()!=gbr::float16 || bias.dtype()!=gbr::float16 || table.dtype()!=gbr::float16)
        throw invalid_argument("Unexpected visual position layout");
    static auto kernel=vision_library().pipeline("visual_positions");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{x.size()/128,1,1},{128,1,1},{in(0),in(1),in(2),in(3),in(4),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{x,bias,table,corners,coeff});
}

inline vector<A> visual_heads(const A& qkv,const A& angle){
    int n=qkv.shape(0);
    if(qkv.shape()!=gbr::Shape{n,3456} || qkv.dtype()!=gbr::float16)
        throw invalid_argument("Unexpected vision QKV layout");
    static auto kernel=vision_library().pipeline("visual_heads");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(n),16,1},{36,1,1},{in(0),in(1),out(0),out(1),out(2)}}
    },initializer_list<size_t>{});
    return A::make_arrays(vector<gbr::Shape>(3,{1,16,n,72}),vector<gbr::Dtype>(3,gbr::float16),plan,{qkv,angle});
}

inline A multimodal_rope(const A& x,const A& angle){
    static auto kernel=vision_library().pipeline("multimodal_rope");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(x.shape(2)),size_t(x.shape(1)),1},{size_t(x.shape(3)),1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{gbr::contiguous(x),angle});
}
}
