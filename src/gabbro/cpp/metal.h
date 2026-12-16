#pragma once
#include "metal_plan.h"
#include "sparse_gqa_attention.h"

// Sorted route block layout matches the oMLX affine gather kernel.
inline vector<A> route_blocks(const A& sorted){
    static auto kernel=native::Library(R"metal(
    #include <metal_stdlib>
    using namespace metal;
    kernel void route_blocks(device const uint* indices,device const int& M,
        device int* block_meta,device int* block_count,uint expert [[thread_index_in_threadgroup]]){
        constexpr int BM=32;
        threadgroup atomic_int local_count;
        if (expert == 0) {
            atomic_store_explicit(&local_count, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int lo = 0;
        int hi = M;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (indices[mid] < expert) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int start = lo;

        hi = M;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (indices[mid] <= expert) {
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
            block_meta[slot * 3 + 0] = row;
            block_meta[slot * 3 + 1] = int(expert);
            block_meta[slot * 3 + 2] = rows;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (expert == 0) {
            block_count[0] = atomic_load_explicit(
                &local_count, memory_order_relaxed);
        }
    })metal").pipeline("route_blocks");
    // Each expert can add at most one partially filled block.
    int n=int(sorted.size()),limit=(n+31)/32+256;
    static auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {kernel,{1,1,1},{256,1,1},{native::in(0),native::in(1),native::out(0),native::out(1)}}
    },initializer_list<size_t>{});
    return A::make_arrays({{limit,3},{1}},{mx::int32,mx::int32},plan,{sorted,A(n)});
}

// One group owns the full histogram. The inverse map restores the original
// top-8 order, independently of the order of tokens within an expert.
inline vector<A> route_permutation(const A& flat){
    static auto kernel=native::Library(R"metal(
    #include <metal_stdlib>
    using namespace metal;
    kernel void route_permutation(device const uint* ids,device const int& count,
        device uint* experts,device uint* tokens,device uint* inverse,uint e [[thread_index_in_threadgroup]]){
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
    })metal").pipeline("route_permutation");
    int n=int(flat.size());
    static auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {kernel,{1,1,1},{256,1,1},{native::in(0),native::in(1),native::out(0),native::out(1),native::out(2)}}
    },initializer_list<size_t>{});
    return A::make_arrays({{n},{n},{n}},vector<mx::Dtype>(3,mx::uint32),plan,{mx::contiguous(flat),A(n)});
}

template<bool Sorted>
inline A combine_routes(const A& out,const A& scores,const vector<A>& layout){
    static auto kernel=native::Library(string("#define SORTED ")+(Sorted?"1":"0")+R"metal(
    #include <metal_stdlib>
    using namespace metal;
    kernel void combine_routes(device const half* values,
#if SORTED
        device const uint* inverse,
#endif
        device const half* scores,device half* result,uint3 thread_position_in_grid [[thread_position_in_grid]]){
        uint row=thread_position_in_grid.y;
        uint column=thread_position_in_grid.x*4;
        half4 acc=half4(0);
        for(uint i=0;i<8;i++){
            uint slot=row*8+i;
#if SORTED
            slot=inverse[slot];
#endif
            auto p=values+slot*2048+column;
            half4 weighted=half4(float4(p[0],p[1],p[2],p[3])*float(scores[row*8+i]));
            acc=half4(float4(acc)+float4(weighted));
        }
        for(uint i=0;i<4;i++) result[row*2048+column+i]=acc[i];
    })metal").pipeline("combine_routes");
    int n=scores.shape(0);
    vector<A> inputs={mx::contiguous(out)};
    vector<native::Binding> bindings={native::in(0)};
    if constexpr(Sorted){
        inputs.push_back(layout[2]);
        bindings.push_back(native::in(1));
    }
    bindings.push_back(native::in(inputs.size()));
    inputs.push_back(mx::contiguous(scores));
    bindings.push_back(native::out(0));
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {kernel,{2,size_t(n),1},{256,1,1},bindings}
    },initializer_list<size_t>{});
    return A({n,2048},mx::float16,plan,inputs);
}
