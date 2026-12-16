// SPDX-License-Identifier: Apache-2.0
// Projection arithmetic adapted from oMLX 0.8.6rc2 hc_fused.py and hc_projection.py.
#pragma once
#include "metal_plan.h"

namespace hc {
inline const string projection_math=R"msl(
using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {
    return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits);
}

template <int bits>
inline constexpr short hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
}

template <typename T, int N, int bits>
inline float hc_load_vector(const device T* x, thread float* xt) {
    float sum = 0.0f;
    if constexpr(bits==2 || bits==3){
        constexpr uint pack=bits==2?4:8;
        for(uint i=0;i<N;i+=pack){
            float subtotal=0;
            for(uint j=0;j<pack;j++){
                float value=x[i+j];
                subtotal+=value;
                xt[i+j]=value/float(1u<<((j*bits)%8));
            }
            sum+=subtotal;
        }
    } else if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}

template <int N, int bits>
inline float hc_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if constexpr(bits==2){
        for(int i=0;i<N;i+=4){
            uint code=w[i/4];
            accum+=xt[i]*(code&3)+xt[i+1]*(code&12)+xt[i+2]*(code&48)+xt[i+3]*(code&192);
        }
    } else if constexpr(bits==3){
        for(int i=0;i<N;i++){
            int byte=i*3/8,shift=i*3%8;
            accum+=xt[i]*(w[byte]&(7u<<shift));
            if(shift>5) accum+=(xt[i]*256.f)*(w[byte+1]&(7u>>(8-shift)));
        }
    } else if (bits == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < N / 4; ++i) {
            accum +=
                (xt[4 * i] * (ws[i] & 0x000f)
                 + xt[4 * i + 1] * (ws[i] & 0x00f0)
                 + xt[4 * i + 2] * (ws[i] & 0x0f00)
                 + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
    } else if (bits == 5) {
        for (int i = 0; i < N / 8; ++i) {
            xt += 8 * i;
            w += 5 * i;
            accum += (w[0] & 0x1f) * xt[0];
            accum += (w[0] & 0xe0) * xt[1];
            accum += (w[1] & 0x3) * (xt[1] * 256.0f);
            accum += (w[1] & 0x7c) * xt[2];
            accum += (w[1] & 0x80) * xt[3];
            accum += (w[2] & 0xf) * (xt[3] * 256.0f);
            accum += (w[2] & 0xf0) * xt[4];
            accum += (w[3] & 0x1) * (xt[4] * 256.0f);
            accum += (w[3] & 0x3e) * xt[5];
            accum += (w[3] & 0xc0) * xt[6];
            accum += (w[4] & 0x7) * (xt[6] * 256.0f);
            accum += (w[4] & 0xf8) * xt[7];
        }
    } else if (bits == 6) {
        for (int i = 0; i < N / 4; ++i) {
            xt += 4 * i;
            w += 3 * i;
            accum += (w[0] & 0x3f) * xt[0];
            accum += (w[0] & 0xc0) * xt[1];
            accum += (w[1] & 0x0f) * (xt[1] * 256.0f);
            accum += (w[1] & 0xf0) * xt[2];
            accum += (w[2] & 0x03) * (xt[2] * 256.0f);
            accum += (w[2] & 0xfc) * xt[3];
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
    }
    return scale * accum + sum * bias;
}


template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}
)msl";
}

namespace native {
inline string affine_source(int inputs,int outputs,int bits,int group_size=64,int tile=1,int columns=4){
    return "constant constexpr int INPUTS="+to_string(inputs)+",OUTPUTS="+to_string(outputs)+
           ",GS="+to_string(group_size)+",BITS="+to_string(bits)+",TILE="+to_string(tile)+
           ",columns="+to_string(columns)+R"msl(;
kernel void affine_rows(device const half* x,device const uchar* weights,
                     device const half* scales,device const half* biases,
                     device half* logits,
#ifdef DRAFT_ROWS
                     device const int* selection,
#endif
                     uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    constexpr int pack=hc_pack_factor<BITS>();
    constexpr int width=(BITS==2 || INPUTS%(64*pack)?1:2)*pack;
    uint base=(group.x*2+simd)*columns;
    if(base>=OUTPUTS) return;
    float acc[TILE][columns]={};
    for(uint k=lane*width;k<INPUTS;k+=32*width){
        float v[TILE][width],sum[TILE];
        for(uint r=0;r<TILE;r++)
            sum[r]=hc_load_vector<half,width,BITS>(x+(group.y*TILE+r)*INPUTS+k,v[r]);
        for(uint i=0;i<columns;i++){
            uint row=min(base+i,uint(OUTPUTS-1));
#ifdef DRAFT_ROWS
            if(row>=uint(selection[0])) row=selection[2+row-selection[0]];
#endif
            uint g=row*(INPUTS/GS)+k/GS;
            auto block=weights+row*(INPUTS*BITS/8)+k*BITS/8;
            float scale=scales[g],bias=biases[g];
            for(uint r=0;r<TILE;r++)
                acc[r][i]+=hc_qdot<width,BITS>(block,v[r],scale,bias,sum[r]);
        }
    }
    for(uint r=0;r<TILE;r++) for(uint i=0;i<columns;i++){
        float value=simd_sum(acc[r][i]);
        if(!lane && base+i<OUTPUTS) logits[(group.y*TILE+r)*OUTPUTS+base+i]=half(value);
    }
}
)msl";
}

inline Dispatch affine_dispatch(int inputs,int outputs,int bits,int group,int n,vector<Binding> bindings){
    // Shared blocks retain each row's single-token reduction order.
    bool wide=inputs>=2048 && outputs>=2048 && group==64 && (bits==5 || bits==6 || bits==8);
    int tile=wide && n<=4?n:1;
    int columns=tile>1?2:4;
    static thread_local map<array<int,5>,NS::SharedPtr<MTL::ComputePipelineState>> kernels;
    auto& kernel=kernels[{inputs,outputs,bits,group,tile}];
    if(!kernel){
        Library lib("#include <metal_stdlib>\n"+hc::projection_math+affine_source(inputs,outputs,bits,group,tile,columns));
        kernel=lib.pipeline("affine_rows");
    }
    size_t groups=(outputs+2*columns-1)/(2*columns);
    return {kernel,{groups,size_t(n/tile),1},{64,1,1},std::move(bindings)};
}

inline A affine_rows(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits){
    int inputs=x.shape(-1),outputs=packed.shape(0),n=x.size()/inputs;
    static thread_local map<array<int,4>,array<shared_ptr<Plan>,13>> projections;
    auto& plans=projections[{inputs,outputs,bits,group}];
    shared_ptr<Plan> prompt;
    auto& plan=n>13?prompt:plans.at(n-1);
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
            affine_dispatch(inputs,outputs,bits,group,n,{in(0),in(1),in(2),in(3),out(0)})
        },initializer_list<size_t>{});
    auto shape=x.shape();
    shape.back()=outputs;
    return A(shape,gbr::float16,plan,{x,packed,scales,biases});
}
}
