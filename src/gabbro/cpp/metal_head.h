#pragma once
#include "top_token.h"
#include "metal_projection.h"

namespace native {
template<bool Draft=false>
inline A top_tokens(const A& logits){
    int n=logits.shape(0);
    if(n<1 || n>4 || logits.shape()!=gbr::Shape{n,248320} ||
       logits.dtype()!=gbr::float16 || !logits.flags().row_contiguous)
        throw invalid_argument("Unexpected logits layout");
    static auto top=Library(top_token_source).pipeline("top_token");
    static thread_local shared_ptr<Plan> plans[4];
    auto& plan=plans[n-1];
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {top,{size_t(n),1,1},{1024,1,1},{in(0),out(0)}}
    },initializer_list<size_t>{});
    return A({n},Draft?gbr::int32:gbr::uint32,plan,{logits});
}

inline vector<float> token_scores(const A& logits){
    gbr::eval(logits);
    auto values=logits.data<__fp16>();
    return vector<float>(values,values+logits.size());
}

// selection holds prefix length, total length and optional out-of-prefix IDs.
// Rank by shortlist position so ties match the original concatenated argmax.
inline vector<A> draft_head(const Weights& w,const A& x,const A& selection,int count){
    static Library lib("#include <metal_stdlib>\n#define DRAFT_ROWS 1\n"+hc::projection_math+affine_source(2048,248320,6)+top_token_source);
    static auto project=lib.pipeline("affine_rows"),top=lib.pipeline("top_token");
    static thread_local map<int,shared_ptr<Plan>> plans;
    auto& plan=plans[count];
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        {project,{size_t(count/8),1,1},{64,1,1},{in(0),in(1),in(2),in(3),out(0),in(4)}},
        {top,{1,1,1},{1024,1,1},{out(0),out(1),in(4)}}
    },initializer_list<size_t>{});
    vector<A> args{x,w.at(w.head+".weight"),w.at(w.head+".scales"),w.at(w.head+".biases"),selection};
    return A::make_arrays({{1,count},{1}},{gbr::float16,gbr::int32},plan,args);
}

struct Head {
    shared_ptr<Plan> plans[4],scores_only[4];
    optional<A> logits,ids;
    explicit Head(pair<int,int> bits){
        Library lib(mix_program(bits.first,bits.second,0)+top_token_source);
        auto single=lib.pipeline("hc_down_single"),down=lib.pipeline("hc_down"),up=lib.pipeline("hc_up");
        auto top=lib.pipeline("top_token");
        for(size_t n=1;n<=4;n++){
            auto layout=mix_layout(n,0);
            vector<Dispatch> steps{
                {n==1?single:down,{1,layout.down_groups,n},{layout.down_threads,1,1},{in(0),in(1),in(2),in(3),in(4),tmp(0),tmp(1)}},
                {up,{1,layout.up_groups,n},{layout.up_threads,1,1},{tmp(0),tmp(1),in(5),in(6),in(7),tmp(2)}},
                affine_dispatch(2048,248320,6,64,n,{tmp(2),in(8),in(9),in(10),out(0)}),
            };
            initializer_list<size_t> scratch{n*8192*2,n*4*260*4,n*2048*2};
            scores_only[n-1]=make_shared<Plan>(steps,scratch);
            steps.push_back({top,{n,1,1},{1024,1,1},{out(0),out(1)}});
            plans[n-1]=make_shared<Plan>(std::move(steps),scratch);
        }
    }
    static Head& get(const Weights& w){
        const auto p=w.root+"hyper_connection_mixer.input_mix_weight_";
        auto bits=pair{w.formats.at(p+"down").second,w.formats.at(p+"up").second};
        static thread_local pair<int,int> layout{};
        static thread_local unique_ptr<Head> current;
        if(layout!=bits){
            current=make_unique<Head>(bits);
            layout=bits;
        }
        return *current;
    }
    const uint32_t* run(const Weights& w,const A& x,bool greedy=true){
        const auto& prefix=w.head;
        auto n=x.shape(0);
        if(n<1 || n>4 || x.shape()!=gbr::Shape{n,8192} || x.dtype()!=gbr::float16 ||
           !x.flags().row_contiguous || w.formats.at(prefix)!=pair{64,6} ||
           w.at(prefix+".weight").shape()!=gbr::Shape{248320,384} ||
           w.at(prefix+".weight").dtype()!=gbr::uint32 ||
           w.at(prefix+".scales").shape()!=gbr::Shape{248320,32} ||
           w.at(prefix+".biases").shape()!=gbr::Shape{248320,32} ||
           w.at(prefix+".scales").dtype()!=gbr::float16 || w.at(prefix+".biases").dtype()!=gbr::float16)
            throw invalid_argument("Unexpected target head layout");
        auto hc=w.root+"hyper_connection_mixer.";
        vector<A> args{x,w.at(hc+"hc_norm.weight")};
        for(auto& key:{hc+"input_mix_weight_down",hc+"input_mix_weight_up",prefix})
            for(auto suffix:{".weight",".scales",".biases"}) args.push_back(w.at(key+suffix));
        if(!greedy){
            ids.reset();
            logits.emplace(gbr::Shape{n,248320},gbr::float16,scores_only[n-1],std::move(args));
            eval_decode({*logits});
            return nullptr;
        }
        auto results=A::make_arrays({{n,248320},{n}},{gbr::float16,gbr::uint32},plans[n-1],args);
        eval_decode(results);
        logits=results[0];
        ids=results[1];
        return ids->data<uint32_t>();
    }
};
}
