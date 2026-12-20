#pragma once
#include "rattle/decode.h"
#include "attention_ops.h"
#include "top_mask.h"

namespace native {
inline Library& qsa_library(){
    static Library lib(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void choose_blocks(device const float* scores,device const int& start,
            device const uint& capacity,device uint* selected,uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
            uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
            constexpr uint tx=0,tiles=1,tile=1,local_pass=0,merge_pass=0;
            auto base=scores;
            #define EMIT(slot,id) selected[dst+(slot)]=(id)
        )msl"+string(rattle::radix_select)+R"msl(
        #undef EMIT
        }
        kernel void local_topk(device const float* scores,device const uint& start,device const uint& capacity,
            device const uint& tile,device float* candidates,device uint* ids,
            uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]],
            uint2 grid [[threadgroups_per_grid]]){
            uint row=group.y,tx=group.x,tiles=grid.x;
            constexpr uint local_pass=1,merge_pass=0;
            auto base=scores;
            #define EMIT(slot,id) {candidates[dst+(slot)]=base[id];ids[dst+(slot)]=first+(id);}
        )msl"+string(rattle::radix_select)+R"msl(
        #undef EMIT
        }
        kernel void merge_topk(device const float* candidates,device const uint* ids,
            device const uint& start,device const uint& capacity,device const uint& tile,
            device uint* selected,uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
            constexpr uint tx=0,tiles=1,local_pass=0,merge_pass=1;
            auto base=candidates;
            #define EMIT(slot,id) selected[dst+(slot)]=ids[first+(id)]
        )msl"+string(rattle::radix_select)+R"msl(
        #undef EMIT
        }
        kernel void causal_mask(device const uint* indices,device const int& start,
            device const uint& stride,device bool* mask,uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
        )msl"+string(rattle::causal_mask)+R"msl(
        }
        kernel void partition_index(device const uint* selected,device const uint& start,
            device const uint& buckets,device const uint& words,device uint* index,
            uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
        )msl"+string(rattle::partition_index)+R"msl(
        }
        kernel void order_blocks(device const float* score,device const uint& stride,
            device const uint* selected,device uint* ordered,
            uint lane [[thread_index_in_threadgroup]],uint row [[threadgroup_position_in_grid]]){
        )msl"+string(rattle::order_blocks)+R"msl(
        }
    )msl"+top_mask_source);
    return lib;
}

inline A top_blocks(const A& score,int offset,bool ordered){
    static auto choose=qsa_library().pipeline("choose_blocks"),sort=qsa_library().pipeline("order_blocks");
    int n=score.shape(0);
    auto pick=make_shared<Plan>(vector<Dispatch>{
        {choose,{1,size_t(n),1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    A ids({n,512},gbr::uint32,pick,{score,A(offset),A(offset+n)});
    if(!ordered) return ids;
    auto order=make_shared<Plan>(vector<Dispatch>{
        {sort,{size_t(n),1,1},{256,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A(ids.shape(),gbr::uint32,order,{score,A(score.shape(1)),ids});
}

inline A block_mask(const A& top,int offset){
    static auto mask=qsa_library().pipeline("causal_mask");
    int n=top.shape(0);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {mask,{1,size_t(n),1},{512,1,1},{in(0),in(1),in(2),out(0)}}
    },initializer_list<size_t>{});
    return A({1,1,n,offset+n},gbr::bool_,plan,{gbr::contiguous(top),A(offset),A(offset+n)});
}

struct IndexWrite final:gbr::Primitive {
    IndexWrite():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "QsaIndexWrite";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("QSA requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        static auto kernel=Library(R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void append_index(device const half* old,device const half* rows,device half* dst,
            device const uint& start,constant uint& count,constant uint& stride,constant uint& reuse,constant uint& capacity,
            device const float* scale,device const float* freq,constant uint& transform,
            uint group [[threadgroup_position_in_grid]],uint col [[thread_index_in_threadgroup]]){
        )msl"+string(rattle::append_index)+R"msl(
        })msl").pipeline("append_index");
        auto& dst=y[0];
        auto& old=x[0];
        bool reuse=old.shape()==dst.shape() && old.is_donatable();
        if(reuse) dst.copy_shared_buffer(old);
        else dst.set_data(gbr::allocator::malloc(dst.nbytes()));
        auto& e=gbr::metal::get_command_encoder(stream());
        e.set_compute_pipeline_state(kernel.get());
        e.set_input_array(old,0);
        e.set_input_array(x[1],1);
        e.set_output_array(dst,2);
        e.set_input_array(x[2],3);
        int n=x[1].shape(0);
        e.set_bytes(n,4);
        e.set_bytes(int(x[1].strides(0)),5);
        e.set_bytes(int(reuse),6);
        e.set_bytes(int(dst.shape(0)-8),7);
        e.set_input_array(x.size()==5?x[3]:x[2],8);
        e.set_input_array(x.size()==5?x[4]:x[2],9);
        e.set_bytes(int(x.size()==5),10);
        e.dispatch_threadgroups({size_t(reuse?(n+3)/4+1:dst.shape(0)-7),1,1},{128,1,1});
    }
};

// Eight raw rows cover a partial block plus rollback of a four-row window.
inline A append_index(const optional<A>& previous,const A& rows,const A& start,int capacity,const A* scale=nullptr){
    static auto op=make_shared<IndexWrite>();
    vector<A> inputs{previous?*previous:A(0),rows,start};
    if(scale) inputs.insert(inputs.end(),{*scale,rope_frequencies()});
    return A({8+capacity/4,128},gbr::float16,op,std::move(inputs));
}

inline A pool_keys(const A& rows){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    using namespace metal;
    kernel void pool_keys(device const half* x,device half* keys,
        uint block [[threadgroup_position_in_grid]],uint column [[thread_index_in_threadgroup]]){
    )msl"+string(rattle::pool_keys)+R"msl(
    })msl").pipeline("pool_keys");
    int blocks=rows.shape(0)/4;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t(blocks),1,1},{128,1,1},{in(0),out(0)}}
    },initializer_list<size_t>{});
    return A({blocks,128},gbr::float16,plan,{rows});
}

inline A prompt_score(const A& query,const A& keys){
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void prompt_score(device const half* q,device const half* keys,
        device const int& blocks,device const int& rows,device float* scores,
        uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        constexpr uint prompt=1;
    )msl"+string(rattle::block_scores)+R"msl(
    })msl").pipeline("prompt_score");
    int n=query.shape(2),blocks=keys.shape(2);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t((blocks+7)/8),size_t((n+7)/8),1},{32,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A({n,blocks},gbr::float32,plan,{query,keys,A(blocks),A(n)});
}

inline A score(const A& query,const A& keys){
    if(query.shape(2)>4) return prompt_score(query,keys);
    static auto kernel=Library(R"msl(
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;
    kernel void index_score(device const half* q,device const half* keys,
        device const int& blocks,device const int& rows,device float* scores,
        uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        constexpr uint prompt=0;
    )msl"+string(rattle::block_scores)+R"msl(
    })msl").pipeline("index_score");
    int n=query.shape(2),blocks=keys.shape(2);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{size_t((blocks+7)/8),1,1},{32,1,1},{in(0),in(1),in(2),in(3),out(0)}}
    },initializer_list<size_t>{});
    return A({n,blocks},gbr::float32,plan,{query,keys,A(blocks),A(n)});
}

// Four adjacent softmax partitions share the same sorted four-token blocks.
inline A partition_index(const A& score,const A& start,int capacity,int parts){
    int n=score.shape(0),buckets=parts/4,words=(capacity+32*parts-1)/(32*parts);
    if(capacity>262144 || buckets>256 || buckets*words>2048) throw length_error("QSA partition index exceeds 256K");
    constexpr int tile=4096;
    size_t tiles=(capacity/4+tile-1)/tile,rows=n;
    static thread_local map<pair<int,size_t>,shared_ptr<Plan>> plans;
    auto& plan=plans[{n,tiles}];
    if(!plan){
        auto& lib=qsa_library();
        vector<Dispatch> steps;
        size_t bytes=rows*512*sizeof(uint32_t);
        vector<size_t> offsets{0};
        if(tiles>1){
            offsets.insert(offsets.end(),{bytes,bytes*(1+tiles)});
            bytes*=1+2*tiles;
            steps.push_back({lib.pipeline("local_topk"),{tiles,rows,1},{256,1,1},{in(0),in(1),in(2),in(5),tmp(1),tmp(2)}});
            steps.push_back({lib.pipeline("merge_topk"),{rows,1,1},{256,1,1},{tmp(1),tmp(2),in(1),in(2),in(5),tmp(0)}});
        }else{
            steps.push_back({lib.pipeline("choose_blocks"),{1,rows,1},{256,1,1},{in(0),in(1),in(2),tmp(0)}});
        }
        steps.push_back({lib.pipeline("partition_index"),{rows,1,1},{256,1,1},{tmp(0),in(1),in(3),in(4),out(0)}});
        plan=make_shared<Plan>(std::move(steps),std::move(offsets),bytes);
    }
    // 512 winners and at most one causal tail, two ushort IDs per word.
    return A({n,buckets+257},gbr::uint32,plan,{score,start,A(capacity),A(buckets),A(words),A(tile)});
}

inline shared_ptr<Plan> top_mask_plan(int n){
    static auto kernel=qsa_library().pipeline("top_mask");
    static thread_local map<int,shared_ptr<Plan>> plans;
    auto& plan=plans[n];
    if(!plan){
        if(kernel->threadExecutionWidth()!=32 || kernel->maxTotalThreadsPerThreadgroup()<256)
            throw runtime_error("Unsupported QSA threadgroup layout");
        plan=make_shared<Plan>(vector<Dispatch>{
            {kernel,{1,size_t(n),1},{256,1,1},{in(0),in(1),in(2),in(3),out(0)}}
        },initializer_list<size_t>{});
    }
    return plan;
}

inline A sparse_mask(const A& score,const A& offset,int capacity){
    int n=score.shape(0);
    return A({1,1,n,capacity},gbr::bool_,top_mask_plan(n),
             {score,offset,A(capacity),A({score.shape(1),1},gbr::uint32)});
}
}
