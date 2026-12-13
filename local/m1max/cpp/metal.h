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
