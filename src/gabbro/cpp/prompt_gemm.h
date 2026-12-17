#pragma once
#include "affine_rows.h"
#include <bit>

namespace native {
// A 32x32 output tile reuses both operands across four SIMD groups.
// The packed row is decoded in eight-value runs, including odd bit widths.
inline const string prompt_source=R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Dims {uint m,n,k,span,parts;};
#if SPLIT
using Result=float;
#else
using Result=half;
#endif
kernel void prompt_gemm(device const half* x,device const uchar* packed,
#if BITS!=16
    device const half* scales,device const half* biases,
#endif
    constant Dims& d,
#ifdef EXPERTS
    device const int* blocks,device const int* count,device const uint* tokens,
#endif
    device Result* output,uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]){
    threadgroup half lhs[32*40],rhs[32*40];
    uint first=tile.y*32,base=tile.x*32,limit=d.m;
#ifdef EXPERTS
    if(tile.y>=uint(count[0])) return;
    first=blocks[3*tile.y];
    uint expert=blocks[3*tile.y+1];
    limit=first+blocks[3*tile.y+2];
    uint start=expert*d.n*d.k;
    packed+=start/8*BITS;
    scales+=start/GROUP;
    biases+=start/GROUP;
#endif
    uint row=tid/4,col=tid%4*8;
    uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
    uint m=(warp/2)*16+r,n=(warp%2)*16+c;
    auto acc00=make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto acc01=acc00,acc10=acc00,acc11=acc00;
    uint a=min(first+row,limit-1),b=min(base+row,d.n-1);
#ifdef EXPERTS
    if(d.k==2048) a=tokens[a];
#endif
    uint stride=d.k;
    uint firstK=tile.z*d.span+col;
    device const half* xp=x+a*stride+firstK;
    device const uchar* src=packed+((b*stride+firstK)/8)*BITS;
    uint span=d.span;
    #if BITS==16
    if(tile.z+1==d.parts) span=d.k-tile.z*d.span;
    #endif
    for(uint start=0;start<span;start+=32){
        #if BITS==16
        bool valid=start+col<span;
        half4 w0=valid?*(device const half4*)src:half4(0);
        half4 w1=valid?*(device const half4*)(src+8):half4(0);
        #else
        constexpr bool valid=true;
        uint group=(b*stride+firstK+start)/GROUP;
        float scale=scales[group],bias=biases[group];
        #if BITS==3
        auto bytes=*(device const packed_uchar3*)src;
        uint word=uint(bytes.x)|(uint(bytes.y)<<8)|(uint(bytes.z)<<16);
        ushort4 lo=(ushort4(word)>>ushort4(0,3,6,9))&7;
        ushort4 hi=(ushort4(word>>12)>>ushort4(0,3,6,9))&7;
        half4 w0=fma(half4(lo),half4(scale),half4(bias));
        half4 w1=fma(half4(hi),half4(scale),half4(bias));
        #else
        uint4 lo,hi;
        #if BITS==2
        lo=(uint4(src[0])>>uint4(0,2,4,6))&3;
        hi=(uint4(src[1])>>uint4(0,2,4,6))&3;
        #elif BITS==4
        uint word=*(device const uint*)src;
        lo=(uint4(word)>>uint4(0,4,8,12))&15;
        hi=(uint4(word)>>uint4(16,20,24,28))&15;
        #elif BITS==8
        lo=uint4(*(device const uchar4*)src);
        hi=uint4(*(device const uchar4*)(src+4));
        #else
        uint bits=0;
        #pragma unroll
        for(uint i=0;i<4;i++) bits|=uint(src[i])<<(8*i);
        lo=(uint4(bits)>>uint4(0,BITS,2*BITS,3*BITS))&((1u<<BITS)-1);
        bits>>=4*BITS;
        #pragma unroll
        for(uint i=4;i<BITS;i++) bits|=uint(src[i])<<(8*i-4*BITS);
        hi=(uint4(bits)>>uint4(0,BITS,2*BITS,3*BITS))&((1u<<BITS)-1);
        #endif
        half4 w0=half4(fma(float4(lo),float4(scale),float4(bias)));
        half4 w1=half4(fma(float4(hi),float4(scale),float4(bias)));
        #endif
        #endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4*)(rhs+row*40+col)=w0;
        *(threadgroup half4*)(rhs+row*40+col+4)=w1;
        *(threadgroup half4*)(lhs+row*40+col)=valid?*(device const half4*)xp:half4(0);
        *(threadgroup half4*)(lhs+row*40+col+4)=valid?*(device const half4*)(xp+4):half4(0);
        xp+=32;
        src+=4*BITS;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint k=0;k<32;k+=8){
            simdgroup_half8x8 a0,a1,b0,b1;
            for(uint j=0;j<2;j++){
                a0.thread_elements()[j]=lhs[m*40+k+c+j];
                a1.thread_elements()[j]=lhs[(m+8)*40+k+c+j];
                b0.thread_elements()[j]=rhs[(n+j)*40+k+r];
                b1.thread_elements()[j]=rhs[(n+8+j)*40+k+r];
            }
            simdgroup_multiply_accumulate(acc00,a0,b0,acc00);
            simdgroup_multiply_accumulate(acc01,a0,b1,acc01);
            simdgroup_multiply_accumulate(acc10,a1,b0,acc10);
            simdgroup_multiply_accumulate(acc11,a1,b1,acc11);
        }
    }
    for(uint i=0;i<2;i++){
        uint y=first+m+i*8;
        if(y>=limit) continue;
        device Result* dest=output+(tile.z*d.m+y)*d.n;
        for(uint j=0;j<2;j++){
            uint z=base+n+j;
            if(z<d.n) dest[z]=Result(i?acc10.thread_elements()[j]:acc00.thread_elements()[j]);
            if(z+8<d.n) dest[z+8]=Result(i?acc11.thread_elements()[j]:acc01.thread_elements()[j]);
        }
    }
}
kernel void prompt_sum(device const float* partials,constant Dims& d,
    device half* y,uint i [[thread_position_in_grid]]){
    uint stride=d.m*d.n;
    if(i>=stride) return;
    float sum=0;
    for(uint j=0;j<d.parts;j++) sum+=partials[j*stride+i];
    y[i]=half(sum);
}
)msl";

// Wide 3-16 row products accumulate unrounded affine weights in four
// independent stripes. The 32-row tile path rounds each weight to half.
inline A prompt_matrix(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits){
    int k=x.shape(-1),n=x.size()/k,width=packed.shape(0);
    static thread_local map<pair<int,int>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipeline=pipelines[{group,bits}];
    if(!pipeline) pipeline=Library("#define GROUP "+to_string(group)+"\n#define BITS "+to_string(bits)+"\n"+R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void prompt_matrix(device const half* x,device const uchar* weights,
        device const half* scales,device const half* biases,device const uint& K,
        device const uint& rows,device half* y,uint3 tile [[threadgroup_position_in_grid]],
        uint3 grid [[threadgroups_per_grid]],uint lane [[thread_index_in_simdgroup]],
        uint stripe [[simdgroup_index_in_threadgroup]]){
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint output=tile.x*8+r,token=tile.y*8+c;
        auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for(uint base=stripe*128;base<K;base+=512){
            for(uint j=0;j<16;j++){
                simdgroup_float8x8 a,b;
                for(uint i=0;i<2;i++){
                    uint index=output*K+base+16*c+16*i+j;
                    uint byte=(index/8)*BITS+(j%8)*BITS/8;
                    uint shift=(j*BITS)%8;
                    uint word=weights[byte];
                    if(shift+BITS>8) word|=uint(weights[byte+1])<<8;
                    uint q=(word>>shift)&((1u<<BITS)-1);
                    a.thread_elements()[i]=fma(float(q),float(scales[index/GROUP]),float(biases[index/GROUP]));
                    b.thread_elements()[i]=token+i<rows?float(x[(token+i)*K+base+16*r+j]):0.f;
                }
                simdgroup_multiply_accumulate(acc,a,b,acc);
            }
        }
        threadgroup float2 sums[128];
        sums[stripe*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!stripe){
            float2 total=sums[lane];
            for(uint s=1;s<4;s++) total+=sums[s*32+lane];
            for(uint i=0;i<2;i++) if(token+i<rows) y[(token+i)*grid.x*8+output]=half(total[i]);
        }
    })msl").pipeline("prompt_matrix");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipeline,{size_t(width/8),size_t((n+7)/8),1},{128,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
    },initializer_list<size_t>{});
    auto shape=x.shape();
    shape.back()=width;
    return A(shape,gbr::float16,plan,{x,packed,scales,biases,A(k),A(n)});
}

inline int prompt_parts(int m,int n,int k,int group){
    // Changing the split changes the FP32 reduction tree.
    int tiles=((m+31)/32)*((n+31)/32);
    int parts=max(1,min(512/tiles,k/group));
    while(k%(parts*group)) --parts;
    return parts;
}

inline A tiled_gemm(const A& x,const A& weights,int parts,int bits,int group,
                    initializer_list<A> affine={}){
    int k=x.shape(-1),m=x.size()/k,n=weights.shape(0);
    static thread_local map<array<int,3>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[{group,bits,int(parts>1)}];
    auto& sum=pipelines[{0,0,0}];
    if(!pipe){
        Library lib("#define GROUP "+to_string(group)+"\n#define BITS "+to_string(bits)+
                    "\n#define SPLIT "+to_string(int(parts>1))+"\n"+prompt_source);
        pipe=lib.pipeline("prompt_gemm");
        if(!sum) sum=lib.pipeline("prompt_sum");
    }
    int layout[]={m,n,k,bits==16?k/parts/16*16:k/parts,parts};
    A dims(layout,{5},gbr::int32);
    auto shape=x.shape();
    shape.back()=n;
    vector<A> inputs{x,weights};
    inputs.insert(inputs.end(),affine);
    inputs.push_back(dims);
    vector<Binding> bindings;
    for(size_t i=0;i<inputs.size();i++) bindings.push_back(in(i));
    bindings.push_back(out(0));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipe,{size_t((n+31)/32),size_t((m+31)/32),size_t(parts)},{128,1,1},bindings}
    },initializer_list<size_t>{});
    if(parts==1) return A(shape,gbr::float16,plan,inputs);
    A partials({parts,m,n},gbr::float32,plan,inputs);
    auto reduce=make_shared<Plan>(vector<Dispatch>{
        {sum,{(size_t(m)*n+255)/256,1,1},{256,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    return A(shape,gbr::float16,reduce,{partials,dims});
}

inline int dense_parts(int m,int n,int k){
    if(k<128 || k<max(m,n) || ((m+15)/16)*((n+15)/16)>2048) return 1;
    int tiles=((m+31)/32)*((n+31)/32);
    return clamp(int(bit_ceil(unsigned(k/16/tiles))),2,32);
}

inline const string column_source=R"msl(
#include <metal_stdlib>
using namespace metal;
template<typename X,typename W>
inline float column_dot(device const X* x,device const W* w,uint k,uint m,
                        uint lane,uint warp,threadgroup float* partial){
    if(m==1){
        // A scalar dot groups 16-byte reads into four FP32 accumulators.
        constexpr uint count=sizeof(X)==2 && metal::is_same<W,half>::value?8:4;
        float result=0;
        for(uint base=0;base<k;base+=16384){
            float4 acc=0;
            for(uint offset=lane*count;offset<1024;offset+=32*count){
                uint first=base+warp*1024+offset;
                for(uint j=0;j<count && first+j<k;j++)
                    acc[j%4]=fma(float(x[first+j]),float(w[first+j]),acc[j%4]);
            }
            float sum=simd_sum(acc.x+acc.y+acc.z+acc.w);
            if(!lane) partial[warp]=sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(!warp) result+=simd_sum(lane<16?partial[lane]:0.f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return result;
    }
    uint width=m==0?8:k<=64?4:32,groups=m && k>64 && k>=16*m?8:1;
    float sum=0;
    for(uint i=(warp*32+lane)*4;i<k;i+=width*groups*4){
        for(uint j=0;j<4 && i+j<k;j++) sum=fma(float(x[i+j]),float(w[i+j]),sum);
    }
    for(ushort step=width/2;step>0;step/=2) sum+=simd_shuffle_down(sum,step);
    if(groups==1) return sum;
    if(!lane) partial[warp]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp && !lane) for(uint i=1;i<8;i++) sum+=partial[i];
    return sum;
}
)msl";

inline A dense_projection(const A& x,const A& weight,bool verify=false){
    int k=x.shape(-1),m=x.size()/k,n=weight.shape(0);
    if(weight.ndim()!=2 || weight.shape(1)!=k ||
       (x.dtype()!=gbr::float16 && x.dtype()!=gbr::float32) ||
       (weight.dtype()!=gbr::float16 && weight.dtype()!=gbr::float32))
        throw invalid_argument("Unexpected dense projection layout");
    auto shape=x.shape();
    shape.back()=n;
    auto dtype=x.dtype()==gbr::float32 || weight.dtype()==gbr::float32?gbr::float32:gbr::float16;
    if(!verify && m>1 && n>1 && dtype==gbr::float16 && k%16==0)
        return tiled_gemm(x,weight,dense_parts(m,n,k),16,0);
    auto type=[](gbr::Dtype t){return t==gbr::float16?"half":"float";};
    static thread_local map<string,array<NS::SharedPtr<MTL::ComputePipelineState>,2>> cache;
    string source=string("#define Input ")+type(x.dtype())+"\n#define Weight "+type(weight.dtype())+
                  "\n#define Result "+type(dtype)+"\n";
    auto& pipes=cache[source];
    if(!pipes[0]){
        Library lib(source+column_source+R"msl(
        #include <metal_simdgroup_matrix>
        kernel void dense_vector(device const Input* x,device const Weight* w,constant uint4& d,
            device Result* out,uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint warp [[simdgroup_index_in_threadgroup]]){
            threadgroup float partial[16];
            uint row=pos.y,col=pos.x;
            float acc=column_dot(x+row*d.z,w+col*d.z,d.z,d.w,lane,warp,partial);
            if(!lane && !warp) out[row*d.y+col]=Result(acc);
        }
        kernel void dense_tile(device const Input* x,device const Weight* w,constant uint4& d,
            device Result* out,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
            uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
            uint row=tile.y*8+r,col=tile.x*8+c;
            uint span=d.z/d.w/16*16;
            float2 total=0;
            for(uint p=0;p<d.w;p++){
                auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
                uint length=p+1==d.w?d.z-p*span:span;
                uint tail=d.w==1?length%16:0;
                for(uint block=0;block<length;block+=8){
                    uint i=p*span+(block<tail?length-tail+block:block-((tail+7)/8)*8);
                    simdgroup_float8x8 left,right;
                    for(uint j=0;j<2;j++){
                        left.thread_elements()[j]=row<d.x && i+c+j<d.z?float(x[row*d.z+i+c+j]):0;
                        right.thread_elements()[j]=col+j<d.y && i+r<d.z?float(w[(col+j)*d.z+i+r]):0;
                    }
                    simdgroup_multiply_accumulate(acc,left,right,acc);
                }
                total+=reinterpret_cast<thread float2&>(acc.thread_elements());
            }
            if(row<d.x) for(uint j=0;j<2;j++) if(col+j<d.y) out[row*d.y+col+j]=Result(total[j]);
        })msl");
        pipes={lib.pipeline("dense_vector"),lib.pipeline("dense_tile")};
    }
    bool vector_product=verify || m==1 || n==1;
    // Zero selects the eight-lane reduction for batched single-column verification.
    int outputs=n==1?(verify && m>1?0:m):n;
    int parts=vector_product?outputs:dense_parts(m,n,k);
    size_t tile=vector_product?1:8;
    size_t threads=!vector_product?32:outputs==1?512:outputs && k>64 && k>=16*outputs?256:32;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipes[vector_product?0:1],{(n+tile-1)/tile,(m+tile-1)/tile,1},{threads,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(shape,dtype,plan,{x,weight,A({m,n,k,parts})});
}

inline A prompt_gemm(const A& x,const A& weights,const A& scales,const A& biases,int group,int bits,bool verifying=false){
    int k=x.shape(-1),m=x.size()/k,n=weights.shape(0);
    if((group!=32 && group!=64 && group!=128) || bits<2 || bits>8 || bits==7 ||
       x.dtype()!=gbr::float16 || k%group || weights.shape()!=gbr::Shape{n,k*bits/32} ||
       weights.dtype()!=gbr::uint32 || scales.dtype()!=gbr::float16 || biases.dtype()!=gbr::float16 ||
       scales.shape()!=gbr::Shape{n,k/group} || biases.shape()!=scales.shape())
        throw invalid_argument("Unexpected prompt projection layout");
    if(!verifying && m>=3 && m<=16 && k>=512 && n>=512 && k%128==0 && n%16==0 && int64_t(k)*n>=(1<<21))
        return prompt_matrix(x,weights,scales,biases,group,bits);
    int limit=max(k,n)<=2048?14:max(k,n)<=4096?10:7;
    if(verifying || m<limit)
        return affine_rows(x,weights,scales,biases,group,bits);
    int parts=prompt_parts(m,n,k,group);
    return tiled_gemm(x,weights,parts,bits,group,{scales,biases});
}
}
