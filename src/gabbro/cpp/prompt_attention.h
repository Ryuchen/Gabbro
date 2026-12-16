#pragma once
#include "metal_plan.h"

namespace native {
inline A prompt_attention(const A& q,const A& k,const A& v){
    static auto lib=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    struct Dims {uint rows,length;};
    template<bool scores>
    inline void product(device const half* x,device const half* weights,device half* y,
                        constant Dims& d,uint3 tile,uint lane){
        uint row=tile.y*16+(lane&16)/4+((lane>>1)&3);
        uint col=tile.x*16+((lane>>1)&4)+2*(lane&1);
        uint width=scores?256:d.length,columns=scores?d.length:256;
        x+=tile.z*d.rows*width;
        weights+=(tile.z/8)*d.length*256;
        y+=tile.z*d.rows*columns;
        auto a=make_filled_simdgroup_matrix<float,8,8>(0.f);
        auto b=a,c=a,e=a;
        // The unaligned 16-element tail precedes all complete K tiles.
        uint full=width&~15u,tail=width!=full?16:0;
        for(uint i=0;i<full+tail;i+=8){
            uint base=i<tail?full+i:i-tail;
            simdgroup_half8x8 l0,l1,r0,r1;
            for(uint j=0;j<2;j++){
                uint t=base+col%8+j,s=base+row%8;
                half u=t<width && row<d.rows?x[row*width+t]:0.h;
                half h=t<width && row+8<d.rows?x[(row+8)*width+t]:0.h;
                l0.thread_elements()[j]=scores?u*0.0625h:u;
                l1.thread_elements()[j]=scores?h*0.0625h:h;
                uint z=col+j;
                if(scores){
                    r0.thread_elements()[j]=z<columns?weights[z*256+s]:0.h;
                    r1.thread_elements()[j]=z+8<columns?weights[(z+8)*256+s]:0.h;
                }else{
                    r0.thread_elements()[j]=s<width?weights[s*256+z]:0.h;
                    r1.thread_elements()[j]=s<width?weights[s*256+z+8]:0.h;
                }
            }
            simdgroup_multiply_accumulate(a,l0,r0,a);
            simdgroup_multiply_accumulate(b,l0,r1,b);
            simdgroup_multiply_accumulate(c,l1,r0,c);
            simdgroup_multiply_accumulate(e,l1,r1,e);
        }
        for(uint i=0;i<2;i++){
            uint r=row+i*8;
            if(r>=d.rows) continue;
            for(uint j=0;j<2;j++){
                uint z=col+j,end=d.length-d.rows+r;
                if(z<columns) y[r*columns+z]=scores && z>end?-INFINITY:half(i?c.thread_elements()[j]:a.thread_elements()[j]);
                if(z+8<columns) y[r*columns+z+8]=scores && z+8>end?-INFINITY:half(i?e.thread_elements()[j]:b.thread_elements()[j]);
            }
        }
    }
    kernel void prompt_qk(device const half* q,device const half* k,constant Dims& d,device half* y,
                          uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        product<true>(q,k,y,d,tile,lane);
    }
    kernel void prompt_pv(device const half* prob,device const half* v,constant Dims& d,device half* y,
                          uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        product<false>(prob,v,y,d,tile,lane);
    }
    kernel void prompt_prob(device const half* scores,constant Dims& d,device half* prob,
        uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]],
        uint count [[simdgroups_per_threadgroup]]){
        threadgroup float scratch[32];
        float values[4],peak=-FLT_MAX;
        uint base=row*d.length+tid*4;
        for(uint j=0;j<4;j++){
            values[j]=tid*4+j<d.length?float(scores[base+j]):-INFINITY;
            peak=max(peak,values[j]);
        }
        peak=simd_max(peak);
        if(!lane) scratch[warp]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=simd_max(lane<count?scratch[lane]:-FLT_MAX);
        float mass=0;
        for(uint j=0;j<4;j++){
            values[j]=fast::exp(values[j]-peak);
            mass+=values[j];
        }
        mass=simd_sum(mass);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!lane) scratch[warp]=mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale=1.f/simd_sum(lane<count?scratch[lane]:0.f);
        for(uint j=0;j<4;j++) if(tid*4+j<d.length) prob[base+j]=half(values[j]*scale);
    })msl");
    static auto qk=lib.pipeline("prompt_qk"),pv=lib.pipeline("prompt_pv"),prob=lib.pipeline("prompt_prob");
    int n=q.shape(2),len=k.shape(2);
    int layout[]={n,len};
    A dims(layout,{2},mx::int32);
    auto mul=[&](auto kernel,const A& a,const A& b,int width){
        auto plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{size_t(width+15)/16,size_t(n+15)/16,16},{32,1,1},{in(0),in(1),in(2),out(0)}}
        },initializer_list<size_t>{});
        return A({1,16,n,width},mx::float16,plan,{mx::contiguous(a),mx::contiguous(b),dims});
    };
    auto scores=mul(qk,q,k,len);
    auto norm=make_shared<Plan>(vector<Dispatch>{
        {prob,{size_t(n)*16,1,1},{size_t(len+127)/128*32,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    A p(scores.shape(),mx::float16,norm,{scores,dims});
    return mul(pv,p,v,256);
}
}
