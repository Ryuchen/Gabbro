#pragma once
#include "metal_plan.h"

namespace native {
// Follow the eight-row triangular solve and FP32 reduction order of MLX
// gated_delta_update.h. Each SIMD group owns eight value channels.
inline vector<A> prompt_delta(const A& q,const A& k,const A& v,const A& decay,const A& beta,const A& state){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    using Tile=simdgroup_float8x8;

    template<bool Transpose>
    inline Tile load_rows(device const half* x,uint rows,uint stride,uint r,uint c){
        Tile tile;
        for(uint i=0;i<2;i++){
            uint y=Transpose?c+i:r,xpos=Transpose?r:c+i;
            tile.thread_elements()[i]=y<rows?float(x[y*stride+xpos]):0.f;
        }
        return tile;
    }

    template<bool Tail>
    __attribute__((always_inline)) inline void chunk(
        device const half* queries,device const half* keys,device const half* values,
        device const float* decay,device const half* beta,device half* output,thread Tile* state,
        uint head,uint channel,uint r,uint c,uint lane,uint t,uint count,threadgroup float* cache){
        uint rows=Tail?count:8;
        uint gate=t*32+head,value=gate*128+channel;
        auto q=queries+gate/2*128;
        auto k=keys+gate/2*128;
        float log_g=lane<rows?fast::log(max(decay[gate+lane*32],1e-6f)):0.f;
        float prefix=simd_prefix_inclusive_sum(log_g);
        auto sums=cache+(channel/8%4)*8;
        if(lane<8) sums[lane]=prefix;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float row_log=sums[r],last=sums[7];
        float g=fast::exp(row_log),end=fast::exp(last);
        float b=r<rows?float(beta[gate+r*32]):0.f;
        float relative[2],tail[2];
        for(uint i=0;i<2;i++){
            float prior=sums[c+i];
            relative[i]=c+i<=r?fast::exp(row_log-prior):0.f;
            tail[i]=fast::exp(last-prior);
        }
        auto zero=make_filled_simdgroup_matrix<float,8,8>(0.f);
        Tile power=zero,inv;
        #pragma clang loop unroll(full)
        for(uint j=0;j<128;j+=8){
            auto a=load_rows<false>(k+j,rows,2048,r,c);
            auto at=load_rows<true>(k+j,rows,2048,r,c);
            simdgroup_multiply_accumulate(power,a,at,power);
        }
        // L is strictly lower triangular, so L^8 vanishes.
        for(uint i=0;i<2;i++){
            power.thread_elements()[i]*=c+i<r?b:0.f;
            inv.thread_elements()[i]=float(r==c+i)-power.thread_elements()[i];
        }
        for(uint step=0;step<2;step++){
            simdgroup_multiply(power,power,power);
            simdgroup_multiply_accumulate(inv,inv,power,inv);
        }
        Tile prediction=zero,attention=zero,context=zero;
        #pragma clang loop unroll(full)
        for(uint j=0;j<16;j++){
            auto a=load_rows<false>(k+8*j,rows,2048,r,c);
            auto at=load_rows<true>(k+8*j,rows,2048,r,c);
            auto x=load_rows<false>(q+8*j,rows,2048,r,c);
            simdgroup_multiply_accumulate(attention,x,at,attention);
            for(uint i=0;i<2;i++){
                a.thread_elements()[i]*=b;
                x.thread_elements()[i]*=g;
            }
            Tile w;
            simdgroup_multiply(w,inv,a);
            for(uint i=0;i<2;i++) w.thread_elements()[i]*=g;
            simdgroup_multiply_accumulate(prediction,w,state[j],prediction);
            simdgroup_multiply_accumulate(context,x,state[j],context);
        }
        auto v=load_rows<false>(values+value,rows,4096,r,c);
        for(uint i=0;i<2;i++){
            inv.thread_elements()[i]*=relative[i];
            attention.thread_elements()[i]*=relative[i];
            v.thread_elements()[i]*=b;
        }
        Tile delta;
        simdgroup_multiply(delta,inv,v);
        for(uint i=0;i<2;i++) delta.thread_elements()[i]-=prediction.thread_elements()[i];
        simdgroup_multiply_accumulate(context,attention,delta,context);
        if(r<rows) for(uint i=0;i<2;i++) output[value+r*4096+c+i]=half(context.thread_elements()[i]);
        #pragma clang loop unroll(full)
        for(uint j=0;j<16;j++){
            auto at=load_rows<true>(k+8*j,rows,2048,r,c);
            for(uint i=0;i<2;i++) at.thread_elements()[i]*=tail[i];
            Tile change;
            simdgroup_multiply(change,at,delta);
            for(uint i=0;i<2;i++)
                state[j].thread_elements()[i]=fma(end,state[j].thread_elements()[i],change.thread_elements()[i]);
        }
    }

    kernel void prompt_delta(device const half* queries,device const half* keys,device const half* values,
        device const float* decay,device const half* beta,device const float* initial,constant int& n,
        device half* output,device float* final_state,uint3 pos [[thread_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]){
        uint head=pos.z,channel=pos.y*8;
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint offset=(head*128+channel)*128;
        Tile state[16];
        for(uint j=0;j<16;j++) simdgroup_load(state[j],initial+offset+j*8,128,ulong2(0),true);
        threadgroup float cache[32];
        uint t=0;
        #pragma clang loop unroll(full)
        for(;t+8<=uint(n);t+=8)
            chunk<false>(queries,keys,values,decay,beta,output,state,head,channel,r,c,lane,t,8,cache);
        if(t<uint(n))
            chunk<true>(queries,keys,values,decay,beta,output,state,head,channel,r,c,lane,t,uint(n)-t,cache);
        for(uint j=0;j<16;j++) simdgroup_store(state[j],final_state+offset+j*8,128,ulong2(0),true);
    })msl").pipeline("prompt_delta");
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{1,4,32},{32,4,1},{in(0),in(1),in(2),in(3),in(4),in(5),in(6),out(0),out(1)}}
    },initializer_list<size_t>{});
    return A::make_arrays({v.shape(),state.shape()},{gbr::float16,gbr::float32},plan,
                          {q,k,v,decay,beta,state,A(q.shape(1))});
}
}
