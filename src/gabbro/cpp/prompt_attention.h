#pragma once
#include "kv_int8.h"

namespace native {
// A full initial chunk has no partial query or key tiles. Each SIMD pair
// sums the two 128-channel dot products before the online softmax.
inline A full_prompt_attention(const A& q,const A& k,const A& projection){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    [[max_total_threads_per_threadgroup(256)]] kernel void fused_prompt(device const half* q,device const half* k,device const half* v,
        device half* out,uint3 tile [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
        uint side=warp%2,group=warp/2,tid=warp*32+lane;
        constexpr uint n=2048;
        uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
        uint row=tile.x*32+group*8+r;
        uint off=(tile.y*n+row)*256+side*128+c;
        q+=off;
        out+=off;
        k+=(tile.y/8)*n*256;
        v+=(tile.y/8)*256;
        float peak=-FLT_MAX,mass=0;
        half2 query[16];
        float2 result[16];
        #pragma unroll
        for(ushort i=0;i<16;i++){
            result[i]=0;
            query[i]=*(device const half2*)(q+i*8);
        }
        threadgroup half cache[24*256];
        threadgroup float4 sums[256];
        for(uint base=0;base<tile.x*32+32;base+=16){
            uint y=tid/16,z=tid%16*8;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint e=0;e<16;e+=4){
                uint d=(tid%64)*4;
                uint l=tid/64+e;
                for(uint j=0;j<4;j++) cache[(d+j)*24+l]=k[(base+l)*256+d+j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto lo=make_filled_simdgroup_matrix<float,8,8>(0.f);
            auto hi=lo;
            #pragma unroll
            for(ushort i=0;i<16;i++){
                simdgroup_half8x8 left,right0,right1;
                reinterpret_cast<thread half2&>(left.thread_elements())=query[i];
                reinterpret_cast<thread half2&>(right0.thread_elements())=*(threadgroup half2*)(cache+(side*128+i*8+r)*24+c);
                reinterpret_cast<thread half2&>(right1.thread_elements())=*(threadgroup half2*)(cache+(side*128+i*8+r)*24+c+8);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(lo,left,right0,lo);
                simdgroup_multiply_accumulate(hi,left,right1,hi);
            }
            float4 a=float4(reinterpret_cast<thread float2&>(lo.thread_elements()),reinterpret_cast<thread float2&>(hi.thread_elements()));
            sums[tid]=a;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            a=(a+sums[tid^32])*(M_LOG2E_F/16.f);
            if(base>=tile.x*32){
                for(uint i=0;i<4;i++) if(base+(i/2)*8+c+i%2>row) a[i]=-INFINITY;
            }
            for(uint j=0;j<2;j++){
                *((threadgroup half4*)(cache+y*264+z+j*128))=*((device const half4*)(v+(base+y)*512+z+j*128));
                *((threadgroup half4*)(cache+y*264+z+j*128+4))=*((device const half4*)(v+(base+y)*512+z+j*128+4));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float next=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
            next=max(next,simd_shuffle_xor(next,1));
            next=max(next,simd_shuffle_xor(next,8));
            float factor=fast::exp2(peak-next);
            a=fast::exp2(a-next);
            float2 s=float2(a.x+a.y,a.z+a.w);
            s+=simd_shuffle_xor(s,1);
            s+=simd_shuffle_xor(s,8);
            mass=mass*factor+(s.x+s.y);
            peak=next;
            reinterpret_cast<thread float2&>(lo.thread_elements())=a.xy;
            reinterpret_cast<thread float2&>(hi.thread_elements())=a.zw;
            #pragma unroll
            for(ushort i=0;i<16;i++){
                simdgroup_float8x8 accum;
                reinterpret_cast<thread float2&>(accum.thread_elements())=result[i]*factor;
                simdgroup_half8x8 v0,v1;
                reinterpret_cast<thread half2&>(v0.thread_elements())=*(threadgroup half2*)(cache+r*264+side*128+i*8+c);
                reinterpret_cast<thread half2&>(v1.thread_elements())=*(threadgroup half2*)(cache+(r+8)*264+side*128+i*8+c);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(accum,lo,v0,accum);
                simdgroup_multiply_accumulate(accum,hi,v1,accum);
                result[i]=reinterpret_cast<thread float2&>(accum.thread_elements());
            }
        }
        #pragma unroll
        for(ushort i=0;i<16;i++) *(device half2*)(out+i*8)=half2(result[i]/mass);
    })msl").pipeline("fused_prompt");
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{64,16,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(q.shape(),gbr::float16,plan,{gbr::contiguous(q),gbr::contiguous(k),gbr::contiguous(projection)});
}

template<bool packed> inline A prompt_product(const A& q,const A& k,const A& v,const optional<A>& mask=nullopt){
    static auto lib=Library(kv_source(packed)+R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    struct Dims {uint rows,length,value_head,value_row;};
    template<bool scores>
    inline void product(device const half* x,device const half* weights,device half* y,
                        constant Dims& d,uint3 tile,uint lane,device const bool* mask=nullptr){
        uint row=tile.y*16+(lane&16)/4+((lane>>1)&3);
        uint col=tile.x*16+((lane>>1)&4)+2*(lane&1);
        uint width=scores?256:d.length,columns=scores?d.length:256;
        x+=tile.z*d.rows*width;
        weights+=(tile.z/8)*(scores?d.length*(KV8?136:256):d.value_head);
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
                    r0.thread_elements()[j]=z<columns?kv_read(weights+z*(KV8?136:256),s):0.h;
                    r1.thread_elements()[j]=z+8<columns?kv_read(weights+(z+8)*(KV8?136:256),s):0.h;
                }else{
                    r0.thread_elements()[j]=s<width?kv_read(weights+s*d.value_row,z):0.h;
                    r1.thread_elements()[j]=s<width?kv_read(weights+s*d.value_row,z+8):0.h;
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
                if(z<columns){
                    bool hidden=scores && (mask?!mask[r*columns+z]:z>end);
                    y[r*columns+z]=hidden?-INFINITY:half(i?c.thread_elements()[j]:a.thread_elements()[j]);
                }
                if(z+8<columns){
                    bool hidden=scores && (mask?!mask[r*columns+z+8]:z+8>end);
                    y[r*columns+z+8]=hidden?-INFINITY:half(i?e.thread_elements()[j]:b.thread_elements()[j]);
                }
            }
        }
    }
    kernel void prompt_qk(device const half* q,device const half* k,constant Dims& d,device half* y,
                          uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        product<true>(q,k,y,d,tile,lane);
    }
    kernel void masked_qk(device const half* q,device const half* k,constant Dims& d,
                          device const bool* mask,device half* y,uint3 tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]){
        product<true>(q,k,y,d,tile,lane,mask);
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
    }
    kernel void long_prob(device const half* scores,constant Dims& d,device half* prob,
        uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
        scores+=row*d.length;
        prob+=row*d.length;
        threadgroup float2 sums[32];
        float peak=-FLT_MAX,mass=0;
        for(uint i=4*tid;i<d.length;i+=4096){
            float next=peak;
            float values[4];
            for(uint j=0;j<4;j++){
                values[j]=i+j<d.length?float(scores[i+j]):-INFINITY;
                next=max(next,values[j]);
            }
            mass*=fast::exp(peak-next);
            for(uint j=0;j<4;j++) mass+=fast::exp(values[j]-next);
            peak=next;
        }
        float top=simd_max(peak);
        float sum=simd_sum(mass*fast::exp(peak-top));
        if(!lane) sums[warp]=float2(top,sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 partial=sums[lane];
        peak=simd_max(partial.x);
        float scale=1.f/simd_sum(partial.y*fast::exp(partial.x-peak));
        for(uint i=4*tid;i<d.length;i+=4096)
            for(uint j=0;j<4 && i+j<d.length;j++) prob[i+j]=half(fast::exp(float(scores[i+j])-peak)*scale);
    })msl");
    static auto qk=lib.pipeline("prompt_qk"),pv=lib.pipeline("prompt_pv"),prob=lib.pipeline("prompt_prob");
    static auto masked=lib.pipeline("masked_qk"),loop=lib.pipeline("long_prob");
    int n=q.shape(2),len=k.shape(2);
    // The first chunk can read the original [token, head * width] projection.
    bool projected=v.ndim()==2;
    int layout[]={n,len,projected?256:len*v.shape(3),projected?512:v.shape(3)};
    A dims(layout,{4},gbr::int32);
    auto mul=[&](auto kernel,const A& a,const A& b,int width,const optional<A>& selection){
        vector<A> inputs{a,gbr::contiguous(b),dims};
        vector<Binding> bindings{in(0),in(1),in(2)};
        if(selection){
            inputs.push_back(gbr::contiguous(*selection));
            bindings.push_back(in(3));
        }
        bindings.push_back(out(0));
        auto plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{size_t(width+15)/16,size_t(n+15)/16,16},{32,1,1},bindings}
        },initializer_list<size_t>{});
        return A({1,16,n,width},gbr::float16,plan,inputs);
    };
    auto scores=mul(mask?masked:qk,q,k,len,mask);
    auto norm=make_shared<Plan>(vector<Dispatch>{
        {len>4096?loop:prob,{size_t(n)*16,1,1},{size_t(min(4096,len)+127)/128*32,1,1},{in(0),in(1),out(0)}}
    },initializer_list<size_t>{});
    A p(scores.shape(),gbr::float16,norm,{scores,dims});
    return mul(pv,p,v,256,nullopt);
}

inline A prompt_attention(const A& q,const A& k,const A& v,const optional<A>& mask=nullopt){
    return k.shape(3)==packed_width?prompt_product<true>(q,k,v,mask):prompt_product<false>(q,k,v,mask);
}
}
