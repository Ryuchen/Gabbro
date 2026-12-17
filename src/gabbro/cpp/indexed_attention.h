#pragma once
#include "kv_int8.h"

namespace native {
// The QSA-72 path processes 512 selected four-token blocks. The last
// incomplete block has its own softmax update after the 32 full tiles.
struct IndexedAttention final:gbr::Primitive {
    int offset;
    explicit IndexedAttention(int start):Primitive(gbr::default_stream(gbr::Device::gpu)),offset(start){}
    const char* name() const override{return "IndexedAttention";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("Indexed attention requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        if(x[1].shape(3)==packed_width) run<true>(x,y);
        else run<false>(x,y);
    }
    template<bool packed> void run(const vector<A>& x,vector<A>& y){
        static auto kernel=Library(kv_source(packed)+R"msl(
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        struct Layout {uint rows,start,kh,ks,vh,vs;};
        [[max_total_threads_per_threadgroup(128)]] kernel void indexed_attention(device const half* q,device const half* k,device const half* v,
            device const uint* selected,constant Layout& d,device half* out,
            uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]){
            uint r=(lane&16)/4+((lane>>1)&3),c=((lane>>1)&4)+2*(lane&1);
            uint head=tile.y*8+r,end=d.start+tile.x+1;
            uint index=(head*d.rows+tile.x)*256+c;
            q+=index;
            out+=index+warp*64;
            k+=tile.y*d.kh;
            v+=tile.y*d.vh;
            selected+=tile.x*512;
            float peak=-FLT_MAX,mass=0;
            float2 result[8];
            for(uint i=0;i<8;i++) result[i]=0;
            threadgroup uint rows[64];
            threadgroup float2 exchange[256];
            for(uint block=0;block<32+uint(end%4!=0);block++){
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint slot=warp*32+lane;
                if(slot<64){
                    uint pos;
                    if(block<32){
                        uint id=selected[block*16+slot/4];
                        pos=id<end/4?id*4+slot%4:end;
                    }else pos=end-end%4+slot;
                    rows[slot]=pos;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint2 keypos[2];
                for(uint j=0;j<2;j++) keypos[j]=uint2(rows[warp*16+j*8+c],rows[warp*16+j*8+c+1]);
                float2 score[8];
                for(uint j=0;j<2;j++) score[j]=0;
                #pragma clang loop unroll_count(8)
                for(uint i=0;i<256;i+=8){
                    simdgroup_half8x8 query;
                    reinterpret_cast<thread half2&>(query.thread_elements())=*(device const half2*)(q+i);
                    #pragma unroll
                    for(uint j=0;j<2;j++){
                        simdgroup_half8x8 key;
                        simdgroup_float8x8 dot;
                        for(uint u=0;u<2;u++){
                            uint t=keypos[j][u];
                            key.thread_elements()[u]=t<end?kv_read(k+t*d.ks,i+r):0.h;
                        }
                        reinterpret_cast<thread float2&>(dot.thread_elements())=score[j];
                        simdgroup_multiply_accumulate(dot,query,key,dot);
                        score[j]=reinterpret_cast<thread float2&>(dot.thread_elements());
                    }
                }
                // Each SIMD group scores 16 keys and writes 64 output channels.
                for(uint j=0;j<2;j++) exchange[(warp*2+j)*32+lane]=score[j];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for(uint j=0;j<8;j++) score[j]=exchange[j*32+lane];
                float next=peak;
                for(uint j=0;j<8;j++){
                    score[j]*=M_LOG2E_F/16.f;
                    for(uint u=0;u<2;u++) if(rows[j*8+c+u]>=end) score[j][u]=-INFINITY;
                    next=max(next,max(score[j].x,score[j].y));
                }
                next=max(next,simd_shuffle_xor(next,1));
                next=max(next,simd_shuffle_xor(next,8));
                float scale=fast::exp2(peak-next),sum=0;
                for(uint j=0;j<8;j++){
                    score[j]=fast::exp2(score[j]-next);
                    float part=score[j].x+score[j].y;
                    part+=simd_shuffle_xor(part,1);
                    sum+=part+simd_shuffle_xor(part,8);
                }
                mass=mass*scale+sum;
                peak=next;
                for(uint i=0;i<8;i++) result[i]*=scale;
                #pragma unroll
                for(uint j=0;j<8;j++){
                    simdgroup_float8x8 prob;
                    reinterpret_cast<thread float2&>(prob.thread_elements())=score[j];
                    uint t=rows[j*8+r];
                    #pragma unroll
                    for(uint i=0;i<8;i++){
                        simdgroup_float8x8 acc;
                        simdgroup_half8x8 value;
                        reinterpret_cast<thread float2&>(acc.thread_elements())=result[i];
                        reinterpret_cast<thread half2&>(value.thread_elements())=
                            t<end?kv_pair(v+t*d.vs,warp*64+8*i+c):half2(0);
                        simdgroup_multiply_accumulate(acc,prob,value,acc);
                        result[i]=reinterpret_cast<thread float2&>(acc.thread_elements());
                    }
                }
            }
            for(uint i=0;i<8;i++) *(device half2*)(out+8*i)=half2(result[i]/mass);
        })msl").pipeline("indexed_attention");
        auto& e=gbr::metal::get_command_encoder(stream());
        array<uint32_t,6> dims{uint32_t(x[0].shape(2)),uint32_t(offset),
            uint32_t(x[1].strides(1)),uint32_t(x[1].strides(2)),
            uint32_t(x[2].strides(1)),uint32_t(x[2].strides(2))};
        y[0].set_data(gbr::allocator::malloc(y[0].nbytes()));
        e.set_compute_pipeline_state(kernel.get());
        for(int i=0;i<4;i++) e.set_input_array(x[i],i);
        e.set_bytes(dims,4);
        e.set_output_array(y[0],5);
        e.dispatch_threadgroups({dims[0],2,1},{128,1,1});
    }
};
inline A indexed_attention(const A& q,const A& k,const A& v,const A& blocks,int offset){
    return A(q.shape(),gbr::float16,make_shared<IndexedAttention>(offset),
             {gbr::contiguous(q),k,v,gbr::contiguous(blocks)});
}
}
