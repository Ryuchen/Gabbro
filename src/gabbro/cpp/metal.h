#pragma once
#include "base.h"
#ifdef M1_KERNELS
#include "sparse_gqa_attention.h"
#include "gather_qmm.h"

inline bool m1max(){
    static bool supported=get<string>(mx::gpu::device_info().at("device_name"))=="Apple M1 Max";
    return supported;
}

// Sorted route block layout matches the oMLX affine gather kernel.
inline vector<A> route_blocks(const A& sorted){
    static auto builder=mx::fast::metal_kernel("m1_routes",{"indices"},{"block_meta","block_count"},R"metal(

        const uint expert = thread_index_in_threadgroup;
        threadgroup atomic_int local_count;
        if (expert == 0) {
            atomic_store_explicit(&local_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (expert >= NUM_EXPERTS) {
            return;
        }

        int lo = 0;
        int hi = M;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (indices[mid] < int(expert)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int start = lo;

        hi = M;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (indices[mid] <= int(expert)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int end = lo;

        for (int row = start; row < end; row += BM) {
            const int rows = min(BM, end - row);
            const int slot = atomic_fetch_add_explicit(
                &local_count, 1, memory_order_relaxed);
            if (slot < MAX_BLOCKS) {
                block_meta[slot * 3 + 0] = row;
                block_meta[slot * 3 + 1] = int(expert);
                block_meta[slot * 3 + 2] = rows;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (expert == 0) {
            block_count[0] = atomic_load_explicit(
                &local_count, memory_order_relaxed);
        }
)metal");
    int n=int(sorted.size()),limit=(n+31)/32+256;
    return builder({mx::astype(sorted,mx::int32)},{{limit,3},{1}},{mx::int32,mx::int32},
                   {256,1,1},{256,1,1},{{"NUM_EXPERTS",256},{"BM",32},{"M",n},{"MAX_BLOCKS",limit}},
                   nullopt,false,{});
}
#endif

// One group owns the full histogram. The inverse map restores the original
// top-8 order, independently of the order of tokens within an expert.
inline vector<A> route_permutation(const A& flat){
    static auto run=mx::fast::metal_kernel("m1_route_permutation",{"ids","count"},
        {"experts","tokens","inverse"},R"metal(
        uint e=thread_index_in_threadgroup;
        threadgroup atomic_uint cursor[256];
        threadgroup uint totals[8];
        atomic_store_explicit(&cursor[e],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=e;i<uint(count);i+=256)
            atomic_fetch_add_explicit(&cursor[ids[i]],1u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n=atomic_load_explicit(&cursor[e],memory_order_relaxed);
        uint start=simd_prefix_exclusive_sum(n);
        if(e%32==31) totals[e/32]=start+n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=0;i<e/32;i++) start+=totals[i];
        atomic_store_explicit(&cursor[e],start,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=e;i<uint(count);i+=256){
            uint id=ids[i],pos=atomic_fetch_add_explicit(&cursor[id],1u,memory_order_relaxed);
            experts[pos]=id;
            tokens[pos]=i/8;
            inverse[i]=pos;
        }
    )metal");
    int n=int(flat.size());
    return run({flat,A(n)},{{n},{n},{n}},vector<mx::Dtype>(3,mx::uint32),
               {256,1,1},{256,1,1},{},nullopt,false,{});
}

inline A combine_routes(const A& out,const A& inverse,const A& scores){
    static auto run=mx::fast::metal_kernel("m1_route_reduce",{"values","inverse","scores"},{"result"},R"metal(
        uint row=thread_position_in_grid.y;
        uint column=thread_position_in_grid.x*4;
        half4 acc=half4(0);
        for(uint i=0;i<8;i++){
            uint slot=row*8+i;
            auto p=values+inverse[slot]*2048+column;
            half4 weighted=half4(float4(p[0],p[1],p[2],p[3])*float(scores[slot]));
            acc=half4(float4(acc)+float4(weighted));
        }
        for(uint i=0;i<4;i++) result[row*2048+column+i]=acc[i];
    )metal");
    int n=scores.shape(0);
    return run({out,inverse,scores},{{n,2048}},{mx::float16},
               {512,n,1},{256,1,1},{},nullopt,false,{})[0];
}
