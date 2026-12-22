#pragma once
#include "top_token.h"
#include "metal_projection.h"

namespace native {
template<bool Draft=false>
inline A top_tokens(const A& logits){
    int n=logits.shape(0);
    auto valid_logits=[&](int width){
        return logits.shape()==gbr::Shape{n,width} && logits.dtype()==gbr::float16 && logits.flags().row_contiguous;
    };
    auto invalid_logits=[]{throw invalid_argument("Unexpected logits layout");};
    constexpr bool draft=Draft;
    auto dtype=gbr::uint32;
    auto signed_ids=[&]{dtype=gbr::int32;};
    auto slot=[&]{
#include "rattle/readout_layout.inc"
    };
    static thread_local shared_ptr<Plan> plans[rattle::model::verification_rows];
    auto& plan=plans[slot()];
    if(!plan) plan=make_shared<Plan>(vector<Dispatch>{
        program::top_token(n)
    },initializer_list<size_t>{});
    return A({n},dtype,plan,{logits});
}

inline vector<float> token_scores(const A& logits){
    gbr::eval(logits);
    auto values=logits.data<__fp16>();
    return vector<float>(values,values+logits.size());
}

inline A draft_confidence(const A& logits,int count){
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        program::draft_confidence()
    },initializer_list<size_t>{});
    return A({1},gbr::float32,plan,{logits,A(count)});
}

// selection holds prefix length, total length and optional out-of-prefix IDs.
// Rank by shortlist position so ties match the original concatenated argmax.
inline vector<A> draft_head(const Weights& w,const A& x,const A& selection,int count){
    static Library lib(rattle::msl::affine_rows(false,"",false,false,true,rattle::msl::projection_math,
        rattle::model::hidden,rattle::model::vocabulary,rattle::model::head_group,rattle::model::head_bits,
        rattle::model::draft_tile,rattle::model::draft_columns,unbounded_rows)+top_token_source);
    static auto project=lib.pipeline(rattle::msl::entry::affine_rows),top=lib.pipeline("top_token");
    static thread_local map<int,shared_ptr<Plan>> plans;
    auto& plan=plans[count];
    bool cached=bool(plan);
    vector<Dispatch> steps;
    vector<A> args;
    auto project_logits=[&]{steps.push_back(program::draft_project(project,count));};
    auto select_top=[&]{steps.push_back(program::draft_top(top));};
    auto publish=[&]{plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});};
    auto bind_hidden=[&]{args.push_back(x);};
    auto bind_head=[&]{w.bind_affine(args,{w.head});};
    auto bind_selection=[&]{args.push_back(selection);};
    auto evaluate=[&](int rows){
        return A::make_arrays({{rows,count},{rows}},{gbr::float16,gbr::int32},plan,args);
    };
#include "rattle/draft_readout.inc"
}

inline A coarse_selection(const Weights& w,const A& x){
    using namespace rattle::model;
    if(w.coarse_head.empty()){
        static auto pack=make_shared<Plan>(vector<Dispatch>{program::pack_draft(vocabulary)},initializer_list<size_t>{});
        const auto& scales=w.at(w.head+".scales");
        w.coarse_head=A::make_arrays({{vocabulary,hidden*3/32},scales.shape()},{gbr::uint32,gbr::float16},
                                     pack,{w.at(w.head+".weight"),scales});
    }
    static auto plan=[]{
        Library lib(rattle::msl::affine_rows(false,"",false,false,false,rattle::msl::projection_math,
                                             hidden,vocabulary,head_group,3,draft_tile,draft_columns,unbounded_rows));
        vector<Dispatch> steps{
            program::coarse_project(lib.pipeline(rattle::msl::entry::affine_rows),vocabulary),
            program::coarse_local(),program::coarse_merge()
        };
        vector<size_t> offsets;
        auto bytes=Workspace::layout(0,SIZE_MAX,{vocabulary*2,64*64*2,64*64*4},
                                     [&](size_t start){offsets.push_back(start);});
        return make_shared<Plan>(std::move(steps),std::move(offsets),bytes,true);
    }();
    return A({66},gbr::int32,plan,{x,w.coarse_head[0],w.coarse_head[1],w.at(w.head+".biases")});
}

struct Head {
    MixPlans plans,scores_only,verification;
    optional<A> logits,ids;
    explicit Head(pair<int,int> bits){
        Library lib(mix_program(bits.first,bits.second,0));
        compile_mix(lib,false,plans,&scores_only,&verification);
    }
    static Head& get(const Weights& w){
        const auto p=w.root+"hyper_connection_mixer.";
        auto bits=pair{w.formats.at(p+rattle::model::mix_parts[0]).second,
                       w.formats.at(p+rattle::model::mix_parts[1]).second};
        static thread_local pair<int,int> layout{};
        static thread_local unique_ptr<Head> current;
        if(layout!=bits){
            current=make_unique<Head>(bits);
            layout=bits;
        }
        return *current;
    }
    const uint32_t* run(const Weights& w,const A& x,bool greedy=true,const A* tokens=nullptr){
        const auto& prefix=w.head;
        auto n=x.shape(0);
        auto valid_input=[&](int width){
            return x.shape()==gbr::Shape{n,width} && x.dtype()==gbr::float16 && x.flags().row_contiguous;
        };
        auto valid_head=[&](int width,int rows,int group,int bits){
            return w.formats.at(prefix)==pair{group,bits} && w.at(prefix+".weight").shape(0)==rows &&
                   w.at(prefix+".scales").dtype()==gbr::float16 &&
                   affine_dimensions(w.at(prefix+".weight"),w.at(prefix+".scales"),w.at(prefix+".biases"),width,group,bits,true);
        };
        auto invalid_head=[]{throw invalid_argument("Unexpected target head layout");};
        vector<A> args;
        auto bind_head=[&]{
            auto hc=w.root+"hyper_connection_mixer.";
            args={x,w.at(hc+"hc_norm.weight")};
            w.bind_affine(args,{hc+rattle::model::mix_parts[0],hc+rattle::model::mix_parts[1],prefix});
        };
        auto evaluate_scores=[&](int rows,unsigned slot){
            ids.reset();
            logits.emplace(gbr::Shape{n,rows},gbr::float16,scores_only[slot],std::move(args));
            eval_decode({*logits});
        };
        auto evaluate_ids=[&](unsigned slot){
            logits.reset();
            if(tokens){
                if(n<2 || tokens->dtype()!=gbr::int32 || tokens->shape()!=gbr::Shape{n} || !tokens->flags().row_contiguous)
                    throw invalid_argument("Invalid verification tokens");
                args.push_back(*tokens);
            }
            ids.emplace(gbr::Shape{n+int(tokens!=nullptr)},gbr::uint32,
                        tokens?verification[slot]:plans[slot],std::move(args));
            eval_decode({*ids});
        };
#include "rattle/head_output.inc"
        return ids?ids->data<uint32_t>():nullptr;
    }
};
}
