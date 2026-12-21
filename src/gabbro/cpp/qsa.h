#pragma once
#include "rattle/decode.h"
#include "attention_ops.h"
#include "top_mask.h"

namespace native {
inline A top_blocks(const A& score,int offset,bool ordered){
    int n=score.shape(0);
    auto choose_blocks=[&](int count,int end){
        auto pick=make_shared<Plan>(vector<Dispatch>{
            program::choose_blocks(n)
        },initializer_list<size_t>{});
        return A({n,count},gbr::uint32,pick,{score,A(offset),A(end)});
    };
    auto order_blocks=[&](const A& ids){
        auto order=make_shared<Plan>(vector<Dispatch>{
            program::order_blocks(n)
        },initializer_list<size_t>{});
        return A(ids.shape(),gbr::uint32,order,{score,A(score.shape(1)),ids});
    };
#include "rattle/qsa_blocks.inc"
}

inline A block_mask(const A& top,int offset){
    int n=top.shape(0);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::causal_mask(n)
    },initializer_list<size_t>{});
    return A({1,1,n,offset+n},gbr::bool_,plan,{gbr::contiguous(top),A(offset),A(offset+n)});
}

struct IndexWrite final:gbr::Primitive {
    IndexWrite():Primitive(gbr::default_stream(gbr::Device::gpu)){}
    const char* name() const override{return "QsaIndexWrite";}
    void eval_cpu(const vector<A>&,vector<A>&) override{throw runtime_error("QSA requires Metal");}
    void eval_gpu(const vector<A>& x,vector<A>& y) override{
        static auto kernel=Library(rattle::msl::append_index).pipeline(rattle::msl::entry::append_index);
        auto& dst=y[0];
        auto& old=x[0];
        bool reuse=rattle::rattle_kv_reuse(old.shape()==dst.shape(),true,true,old.is_donatable());
        auto reuse_storage=[&]{dst.copy_shared_buffer(old);};
        auto allocate_storage=[&]{dst.set_data(gbr::allocator::malloc(dst.nbytes()));};
        auto& e=gbr::metal::get_command_encoder(stream());
        int n=x[1].shape(0),total=dst.shape(0);
        auto inputs=x.size();
        auto encode=[&](int capacity,unsigned scale,unsigned frequency,bool transform){
            program::write_index(e,kernel.get(),old,x[1],dst,x[2],n,x[1].strides(0),reuse,capacity,
                                 x[scale],x[frequency],transform);
        };
        auto dispatch=[&](int capacity,int heads,int width){cache_dispatch(e,true,reuse,n,capacity,heads,width);};
#include "rattle/qsa_write.inc"
    }
};

// The tail ring must retain a partial four-token block across an eight-row rollback.
inline A append_index(const optional<A>& previous,const A& rows,const A& start,int capacity,const A* scale=nullptr){
    static auto op=make_shared<IndexWrite>();
    bool present=previous.has_value(),transform=scale!=nullptr;
    vector<A> inputs;
    auto bind_previous=[&]{inputs.push_back(*previous);};
    auto bind_empty=[&]{inputs.emplace_back(0);};
    auto bind_rows=[&]{inputs.insert(inputs.end(),{rows,start});};
    auto bind_scale=[&]{inputs.push_back(*scale);};
    auto bind_frequency=[&]{inputs.push_back(rope_frequencies());};
    auto output=[&](int count,int width){return A({count,width},gbr::float16,op,std::move(inputs));};
#include "rattle/qsa_index.inc"
}

inline A pool_keys(const A& rows){
    int blocks=rows.shape(0)/4;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::pool_keys(blocks)
    },initializer_list<size_t>{});
    return A({blocks,128},gbr::float16,plan,{rows});
}

inline A prompt_score(const A& query,const A& keys){
    int n=query.shape(2),blocks=keys.shape(2);
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::prompt_score(n,blocks)
    },initializer_list<size_t>{});
    return A({n,blocks},gbr::float32,plan,{query,keys,A(blocks),A(n)});
}

inline A score(const A& query,const A& keys){
    int n=query.shape(2),blocks=keys.shape(2);
    auto score_prompt=[&]{return prompt_score(query,keys);};
    auto score_window=[&]{
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::index_score(blocks)
        },initializer_list<size_t>{});
        return A({n,blocks},gbr::float32,plan,{query,keys,A(blocks),A(n)});
    };
#include "rattle/qsa_score.inc"
}

// Four adjacent softmax partitions share the same sorted four-token blocks.
inline A partition_index(const A& score,const A& start,int capacity,int parts){
    int n=score.shape(0),buckets=0,words=0,tile=0;
    size_t tiles=0,rows=n;
    auto invalid_partition=[]{throw length_error("QSA partition index exceeds 256K");};
    auto set_partition=[&](int groups,int mask_words,int span,size_t count){
        buckets=groups;
        words=mask_words;
        tile=span;
        tiles=count;
    };
#include "rattle/qsa_layout.inc"
    static thread_local map<pair<int,size_t>,shared_ptr<Plan>> plans;
    auto& plan=plans[{n,tiles}];
    if(!plan){
        vector<Dispatch> steps;
        vector<size_t> offsets;
        auto add_offset=[&](size_t offset){offsets.push_back(offset);};
        auto select_local=[&](size_t n,size_t parts){steps.push_back(program::local_topk(n,parts));};
        auto merge_local=[&](size_t n){steps.push_back(program::merge_topk(n));};
        auto select_all=[&](size_t n){steps.push_back(program::choose_partition(n));};
        auto build_index=[&](size_t n){steps.push_back(program::partition_index(n));};
        auto workspace=[&]{
#include "rattle/qsa_partition.inc"
        };
        auto bytes=workspace();
        plan=make_shared<Plan>(std::move(steps),std::move(offsets),bytes);
    }
    // 512 winners and at most one causal tail, two ushort IDs per word.
    return A({n,buckets+257},gbr::uint32,plan,{score,start,A(capacity),A(buckets),A(words),A(tile)});
}

inline shared_ptr<Plan> top_mask_plan(int n){
    static auto kernel=Library(top_mask_source).pipeline("top_mask");
    static thread_local map<int,shared_ptr<Plan>> plans;
    auto& plan=plans[n];
    if(!plan){
        if(kernel->threadExecutionWidth()!=32 || kernel->maxTotalThreadsPerThreadgroup()<256)
            throw runtime_error("Unsupported QSA threadgroup layout");
        plan=make_shared<Plan>(vector<Dispatch>{
            program::top_mask(kernel,n)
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
