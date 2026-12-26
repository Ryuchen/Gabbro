#pragma once
#include "rattle/decode.h"
#include "weights.h"
#include "affine_rows.h"
#include "metal_plan.h"

namespace native {
inline A normalized_embedding(const A& x){
    static thread_local auto plan=make_shared<Plan>(vector<Dispatch>{
        program::normalized_embedding()
    },initializer_list<size_t>{});
    return A({rattle::model::hidden},gbr::float32,plan,{x});
}

inline A label_probabilities(const A& logits,const vector<int>& ids){
    int n=int(ids.size());
    auto score_count=[&]{return logits.size();};
    auto label=[&](unsigned i){return uint64_t(ids[i]);};
    auto invalid_labels=[]{throw invalid_argument("Invalid readout labels");};
#include "rattle/label_layout.inc"
    static thread_local auto plan=make_shared<Plan>(vector<Dispatch>{
        program::label_probabilities()
    },initializer_list<size_t>{});
    return A({n},gbr::float32,plan,{logits,A(ids.begin(),{n},gbr::int32),A(n)});
}

template<int Streams>
inline A embedding_rows(const A& ids,const A& weight,int group=0,int bits=0,
                        const A* scales=nullptr,const A* biases=nullptr){
    static_assert(Streams==4 || Streams==1);
    auto dtype=weight.dtype();
    auto affine_parameters=[&]{return scales && biases;};
    auto missing_parameters=[]{throw invalid_argument("Missing affine embedding parameters");};
    auto select_affine=[&]{dtype=scales->dtype();};
    auto index_rank=[&]{return ids.ndim();};
    auto int_indices=[&]{return ids.dtype()==gbr::int32;};
    auto weight_rank=[&]{return weight.ndim();};
    auto half_type=[&]{return dtype==gbr::float16;};
    auto float_type=[&]{return dtype==gbr::float32;};
    auto invalid_type=[]{throw invalid_argument("Unexpected embedding type");};
    vector<A> inputs{ids,weight};
    auto dense_width=[&]{return weight.shape(1);};
    auto valid_affine=[&](int width){return affine_dimensions(weight,*scales,*biases,width,group,bits,false);};
    auto invalid_dense=[]{throw invalid_argument("Unexpected dense embedding layout");};
    auto invalid_affine=[]{throw invalid_argument("Unexpected affine embedding layout");};
    auto bind_affine=[&]{inputs.insert(inputs.end(),{*scales,*biases});};
    struct Program {
        NS::SharedPtr<MTL::ComputePipelineState> kernel;
        array<shared_ptr<Plan>,4> plans;
    };
    constexpr unsigned streams=Streams;
    auto project=[&](int columns,bool quantized){
        int n=ids.shape(0);
        static thread_local map<array<int,3>,Program> cache;
        auto& program=cache[{bits,group,int(dtype.size())}];
        if(!program.kernel){
            program.kernel=Library(rattle::msl::embedding(Streams,bits,group,dtype==gbr::float16?"half":"float")).pipeline(rattle::msl::entry::token_streams);
        }
        auto plan=row_program(program.plans,n,[&]{return native::program::embedding(program.kernel,quantized,n);});
        return A({n,columns},dtype,plan,std::move(inputs));
    };
#include "rattle/embedding_dispatch.inc"
}

template<int Streams=4>
inline A token_streams(const Weights& w,const A& ids){
    auto p=w.root+"embed_tokens";
    auto& weight=w.at(p+".weight");
    auto vocabulary=weight.shape(0);
    auto format=w.formats.find(p);
    bool quantized=format!=w.formats.end();
    auto wrong_vocabulary=[]{throw invalid_argument("Unexpected vocabulary size");};
    auto dense=[&]{return embedding_rows<Streams>(ids,weight);};
    auto affine=[&]{
        auto [group,bits]=format->second;
        return embedding_rows<Streams>(ids,weight,group,bits,&w.at(p+".scales"),&w.at(p+".biases"));
    };
#include "rattle/embedding_format.inc"
}
inline A ple_rows(const Weights& w,const Weights::Packed& packed){
    int n=packed.rows;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::expand_ple(n)
    },initializer_list<size_t>{});
    return A({n,packed.hidden},gbr::float16,plan,{
        A(packed.w.begin(),{n,packed.weight_width},gbr::uint32),
        A(packed.s.begin(),{n,packed.parameter_width},gbr::uint16),
        A(packed.b.begin(),{n,packed.parameter_width},gbr::uint16),w.at(w.ple+"ngram_embedding.weight_scale")});
}
}
