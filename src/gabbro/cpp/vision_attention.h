#pragma once
#include "metal_plan.h"
namespace native {
inline A visual_attention(const A& q,const A& k,const A& v){
    int n=q.shape(2);
    if(n<=0 || n%4 || q.shape()!=gbr::Shape{1,16,n,72} || k.shape()!=q.shape() || v.shape()!=q.shape() ||
       q.dtype()!=gbr::float16 || k.dtype()!=q.dtype() || v.dtype()!=q.dtype())
        throw invalid_argument("Unexpected vision attention layout");
    // Up to eight patches the reference rounds scaled queries, scores and
    // probabilities to half. Larger grids use online FP32 softmax in tiles of 32.
    auto compile=[](bool small,bool aligned){
        return Library(string("#define SMALL ")+(small?"1":"0")+"\n#define ALIGNED "+(aligned?"1":"0")+"\n"+R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    [[max_total_threads_per_threadgroup(256)]] kernel void visual_attention(device const half* q,device const half* k,device const half* v,
        constant uint& n,device half* out,uint2 tile [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint row=tile.x*64+warp*8+r;
        uint head=tile.y*n*72;
        simdgroup_half8x8 query[9];
        simdgroup_float8x8 result[9];
        #pragma unroll
        for(ushort d=0;d<9;d++){
            reinterpret_cast<thread half2&>(query[d].thread_elements())=(ALIGNED || row<n)?
                *(device const half2*)(q+head+row*72+8*d+c):half2(0);
            if(SMALL) reinterpret_cast<thread half2&>(query[d].thread_elements())*=half(1.f/precise::sqrt(72.f));
            result[d]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        }
        float peak=-INFINITY,mass=0;
        threadgroup half keys[72*32],values[32*72];
        for(uint base=0;base<n;base+=32){
            // Share the transposed K and row-major V tile across eight query groups.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint y=lane;
            #pragma unroll
            for(ushort block=0;block<3;block++){
                uint x=block*32+warp*4;
                if(x<72){
                    uint src=head+(base+y)*72+x;
                    half4 key=(ALIGNED || base+y<n)?*(device const half4*)(k+src):half4(0);
                    for(uint a=0;a<4;a++) keys[(x+a)*32+y]=key[a];
                    *(threadgroup half4*)(values+y*72+x)=(ALIGNED || base+y<n)?*(device const half4*)(v+src):half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 scores[4];
            float next=peak;
            #pragma unroll
            for(ushort j=0;j<4;j++){
                scores[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
                uint col=base+8*j+c;
                #pragma unroll
                for(ushort d=0;d<9;d++){
                    simdgroup_half8x8 key;
                    // The short GEMM handles its eight-channel remainder first.
                    ushort part=SMALL?(d+8)%9:d;
                    uint i=(part*8+r)*32+j*8+c;
                    reinterpret_cast<thread half2&>(key.thread_elements())=*(threadgroup half2*)(keys+i);
                    simdgroup_multiply_accumulate(scores[j],query[part],key,scores[j]);
                }
                thread float2& pair=reinterpret_cast<thread float2&>(scores[j].thread_elements());
                pair=(ALIGNED || col<n)?(SMALL?float2(half2(pair)):pair*((1.f/precise::sqrt(72.f))*M_LOG2E_F)):float2(-INFINITY);
                next=max(next,max(pair.x,pair.y));
            }
            next=max(next,simd_shuffle_xor(next,1));
            next=max(next,simd_shuffle_xor(next,8));
            float factor=fast::exp2(peak-next),sum=0;
            #pragma unroll
            for(ushort j=0;j<4;j++){
                thread float2& pair=reinterpret_cast<thread float2&>(scores[j].thread_elements());
                if(SMALL && j==0){
                    pair=fast::exp(pair-next);
                    float2 l=simd_shuffle(pair,ushort(lane&30));
                    float2 h=simd_shuffle(pair,ushort(lane|1));
                    float norm=l.x+l.y+h.x+h.y;
                    norm+=simd_shuffle_xor(norm,8);
                    pair=float2(half2(pair*(1.f/norm)));
                } else pair=SMALL?float2(0):fast::exp2(pair-next);
                float s=pair.x+pair.y;
                s+=simd_shuffle_xor(s,1);
                s+=simd_shuffle_xor(s,8);
                sum+=s;
            }
            mass=SMALL?1.f:mass*factor+sum;
            peak=next;
            #pragma unroll
            for(ushort d=0;d<9;d++){
                reinterpret_cast<thread float2&>(result[d].thread_elements())*=factor;
            }
            #pragma unroll
            for(ushort j=0;j<4;j++){
                #pragma unroll
                for(ushort d=0;d<9;d++){
                    simdgroup_half8x8 value;
                    uint idx=(j*8+r)*72+d*8+c;
                    reinterpret_cast<thread half2&>(value.thread_elements())=*(threadgroup half2*)(values+idx);
                    simdgroup_multiply_accumulate(result[d],scores[j],value,result[d]);
                }
            }
        }
        if(ALIGNED || row<n){
            #pragma unroll
            for(ushort d=0;d<9;d++){
                float2 x=reinterpret_cast<thread float2&>(result[d].thread_elements());
                *(device half2*)(out+row*1152+tile.y*72+d*8+c)=half2(x/mass);
            }
        }
    })msl").pipeline("visual_attention");
    };
    static auto small=compile(true,false),large=compile(false,false),aligned=compile(false,true);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {n<=8?small:n%64?large:aligned,{size_t(n+63)/64,16,1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A({n,1152},gbr::float16,plan,{q,k,v,A(n,gbr::int32)});
}
}
