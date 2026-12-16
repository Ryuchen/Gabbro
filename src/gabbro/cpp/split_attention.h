#pragma once
#include "metal_plan.h"
namespace native {

// Short causal queries share K and V across four adjacent query heads.
// Bind the evaluated cache strides, including slices of larger KV pages.
struct SplitPrompt final:gbr::Primitive {
    SplitPrompt():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "SplitPrompt";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Split attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        int n=x[0].shape(2),len=x[1].shape(2);
        // MLX 0.32.5 uses 32-key blocks below 1024, then at most 40 partitions.
        int tile=len<1024?32:16;
        int span=tile==32?32:16*((len+639)/640);
        int parts=(len+span-1)/span;
        static thread_local map<int,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
        auto& split=pipelines[tile];
        auto& merge=pipelines[0];
        if(!split){
            Library lib("#define BLOCK "+to_string(tile)+"\n"+R"msl(
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        struct Dims {uint n,len,span,parts,kh,ks,vh,vs;};
        kernel void split_qkv(device const half* q,device const half* k,device const half* v,
            constant Dims& d,device float* partials,device float2* stats,
            uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint warp [[simdgroup_index_in_threadgroup]]){
            uint side=warp%2,group=warp/2,tid=warp*32+lane;
            threadgroup half cache[BLOCK*264];
            threadgroup float2 exchange[256*BLOCK/8];
            uint row=(lane&16)/4+((lane>>1)&3),col=((lane>>1)&4)+2*(lane&1);
            uint head=tile.y*4+group,first=tile.x*d.span,last=d.len-d.n+row;
            constexpr uint block=BLOCK;
            q+=(head*d.n+min(row,d.n-1))*256+col+side*128;
            k+=(head/8)*d.kh;
            v+=(head/8)*d.vh;
            float2 result[16];
            for(uint i=0;i<16;i++) result[i]=0;
            float peak=-FLT_MAX,mass=0;
            for(uint base=first;base<min(first+d.span,d.len);base+=block){
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for(uint t=tid/32;t<block;t+=8){
                    uint z=tid%32*8;
                    for(uint i=0;i<8;i+=4)
                        *(threadgroup half4*)(cache+t*264+z+i)=base+t<d.len?*(device const half4*)(k+(base+t)*d.ks+z+i):half4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float2 score[BLOCK/8];
                float next=peak;
                for(uint j=0;j<block/8;j++){
                    auto dot=make_filled_simdgroup_matrix<float,8,8>(0.f);
                    #pragma unroll
                    for(uint i=0;i<128;i+=8){
                        simdgroup_half8x8 left,right;
                        reinterpret_cast<thread half2&>(left.thread_elements())=*(device const half2*)(q+i);
                        for(uint u=0;u<2;u++){
                            uint t=8*j+col+u;
                            right.thread_elements()[u]=cache[t*264+i+row+side*128];
                        }
                        simdgroup_barrier(mem_flags::mem_none);
                        simdgroup_multiply_accumulate(dot,left,right,dot);
                    }
                    exchange[j*256+tid]=reinterpret_cast<thread float2&>(dot.thread_elements());
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for(uint j=0;j<block/8;j++){
                    float2 pair=exchange[j*256+group*64+lane]+exchange[j*256+group*64+32+lane];
                    pair*=M_LOG2E_F/16.f;
                    for(uint u=0;u<2;u++) if(base+8*j+col+u>last) pair[u]=-FLT_MAX;
                    score[j]=pair;
                    next=max(next,max(pair.x,pair.y));
                }
                for(uint t=tid/32;t<block;t+=8){
                    uint z=tid%32*8;
                    for(uint i=0;i<8;i+=4)
                        *(threadgroup half4*)(cache+t*264+z+i)=base+t<d.len?*(device const half4*)(v+(base+t)*d.vs+z+i):half4(0);
                }
                next=max(next,simd_shuffle_xor(next,1));
                next=max(next,simd_shuffle_xor(next,8));
                float scale=fast::exp2(peak-next),sum=0;
                for(uint j=0;j<block/8;j++){
                    score[j]=fast::exp2(score[j]-next);
                    float s=score[j].x+score[j].y;
                    s+=simd_shuffle_xor(s,1);
                    sum+=s+simd_shuffle_xor(s,8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mass=mass*scale+sum;
                peak=next;
                #pragma unroll
                for(uint i=0;i<16;i++){
                    simdgroup_float8x8 acc;
                    reinterpret_cast<thread float2&>(acc.thread_elements())=result[i]*scale;
                    for(uint j=0;j<block/8;j++){
                        simdgroup_float8x8 a;
                        simdgroup_half8x8 b;
                        uint t=j*8+row;
                        reinterpret_cast<thread float2&>(a.thread_elements())=score[j];
                        reinterpret_cast<thread half2&>(b.thread_elements())=*(threadgroup half2*)(cache+t*264+i*8+col+side*128);
                        simdgroup_barrier(mem_flags::mem_none);
                        simdgroup_multiply_accumulate(acc,a,b,acc);
                    }
                    result[i]=reinterpret_cast<thread float2&>(acc.thread_elements());
                }
            }
            if(row>=d.n) return;
            uint idx=(head*d.n+row)*d.parts+tile.x;
            if(!col && !side) stats[idx]=float2(peak*M_LN2_F,first>last?0.f:mass);
            for(uint i=0;i<16;i++) *(device float2*)(partials+idx*256+side*128+i*8+col)=first>last?float2(0):result[i];
        }
        kernel void merge_qkv(device const float* partials,device const float2* stats,
            constant Dims& d,device half* out,uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]){
            stats+=row*d.parts;
            float peak=-FLT_MAX;
            for(uint i=lane;i<d.parts;i+=32) peak=max(peak,stats[i].x);
            peak=simd_max(peak);
            float mass=0;
            for(uint i=lane;i<d.parts;i+=32) mass+=fast::exp(stats[i].x-peak)*stats[i].y;
            float scale=1.f/simd_sum(mass);
            float4 a=0,b=0;
            partials+=row*d.parts*256+lane*8;
            for(uint i=0;i<d.parts;i++){
                float weight=fast::exp(stats[i].x-peak);
                a+=weight*(*(device const float4*)(partials+i*256));
                b+=weight*(*(device const float4*)(partials+i*256+4));
            }
            out+=row*256+lane*8;
            *(device half4*)out=half4(a*scale);
            *(device half4*)(out+4)=half4(b*scale);
        })msl");
            split=lib.pipeline("split_qkv");
            if(!merge) merge=lib.pipeline("merge_qkv");
        }
        array<uint32_t,8> dims{uint32_t(n),uint32_t(len),uint32_t(span),uint32_t(parts),
            uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),
            uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
        constexpr size_t rows=16*8*40;
        auto scratch=Workspace::acquire(stream(),split->device(),rows*258*sizeof(float));
        auto& e=gbr::metal::get_command_encoder(stream());
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        e.set_compute_pipeline_state(split.get());
        for(int i=0;i<3;i++) e.set_input_array(x[i],i);
        e.set_bytes(dims,3);
        e.set_buffer(scratch.get(),4,0);
        e.set_buffer(scratch.get(),5,rows*256*sizeof(float));
        e.dispatch_threadgroups({size_t(parts),4,1},{256,1,1});
        e.barrier();
        e.set_compute_pipeline_state(merge.get());
        e.set_buffer(scratch.get(),0,0);
        e.set_buffer(scratch.get(),1,rows*256*sizeof(float));
        e.set_bytes(dims,2);
        e.set_output_array(y[0],3);
        e.dispatch_threadgroups({size_t(n)*16,1,1},{32,1,1});
        e.barrier();
    }
};
inline A split_prompt_attention(const A& q,const A& k,const A& v){
    static thread_local auto plan=make_shared<SplitPrompt>();
    return A(q.shape(),gbr::float16,plan,{gbr::contiguous(q),k,v});
}
}
