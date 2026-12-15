#pragma once
#include "base.h"

// FP32 QSA scores are nonnegative. Walk four bytes from high to low to
// find the cutoff, then order just the selected 512 entries.
inline A qsa_top_blocks(const A& score,int offset){
    static auto run=mx::fast::metal_kernel("m1_qsa_radix",{"scores","start","stride"},{"selected"},R"metal(
        uint row=threadgroup_position_in_grid.y, lane=thread_index_in_threadgroup;
        uint valid=(uint(start)+row+1)/4;
        auto base=scores+row*uint(stride);
        threadgroup atomic_uint histogram[256];
        threadgroup uint cutoff,needed;
        threadgroup uint2 counts[8];
        if(lane==0){cutoff=0;needed=512;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mask=0;
        for(int shift=24;shift>=0;shift-=8){
            atomic_store_explicit(&histogram[lane],0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=lane;j<valid;j+=256){
                uint bits=as_type<uint>(abs(base[j]));
                if((bits&mask)==cutoff)
                    atomic_fetch_add_explicit(&histogram[(bits>>shift)&255],1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n=atomic_load_explicit(&histogram[255-lane],memory_order_relaxed);
            uint before=simd_prefix_exclusive_sum(n);
            if(lane%32==31) counts[lane/32]=uint2(before+n,0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=0;i<lane/32;i++) before+=counts[i].x;
            uint rank=needed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(before<rank && rank<=before+n){
                cutoff|=(255-lane)<<shift;
                needed=rank-before;
            }
            mask|=255u<<shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Later equal-score blocks win ties. Compact in reverse and write
        // backwards so stable sorting retains increasing index within ties.
        uint2 scanned=0;
        for(uint step=0;step<valid;step+=256){
            uint j=valid-1-step-lane;
            uint bits=j<valid?as_type<uint>(abs(base[j])):0;
            uint2 hit=uint2(j<valid && bits>cutoff,j<valid && bits==cutoff);
            uint2 pos=uint2(simd_prefix_exclusive_sum(hit.x),simd_prefix_exclusive_sum(hit.y));
            if(lane%32==31) counts[lane/32]=pos+hit;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint2 next=scanned;
            for(uint i=0;i<8;i++){
                if(i<lane/32) pos+=counts[i];
                next+=counts[i];
            }
            pos+=scanned;
            if(hit.x) selected[row*512+511-pos.x]=j;
            if(hit.y && pos.y<needed) selected[row*512+needed-1-pos.y]=j;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            scanned=next;
        }
    )metal");
    int n=score.shape(0);
    auto top=run({score,A(offset),A(score.shape(1))},{{n,512}},{mx::uint32},
                 {256,n,1},{256,1,1},{},nullopt,false,{})[0];
    auto order=mx::argsort(mx::take_along_axis(score,top,1),1);
    return mx::take_along_axis(top,order,1);
}

// Top entries are distinct complete blocks. The causal tail is disjoint.
inline A qsa_decode_mask(const A& top,int offset){
    static auto run=mx::fast::metal_kernel("m1_qsa_decode_mask",{"indices","start","stride"},{"mask"},R"metal(
        uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
        uint end=uint(start)+row+1;
        auto out=mask+row*uint(stride);
        for(uint i=lane;i<uint(stride);i+=512) out[i]=false;
        threadgroup_barrier(mem_flags::mem_device);
        uint base=indices[row*512+lane]*4;
        for(uint i=0;i<4;i++) out[base+i]=true;
        if(lane<end%4) out[end-1-lane]=true;
    )metal");
    int n=top.shape(0);
    return run({mx::contiguous(top),A(offset),A(offset+n)},{{1,1,n,offset+n}},{mx::bool_},
               {512,n,1},{512,1,1},{},nullopt,false,{})[0];
}
