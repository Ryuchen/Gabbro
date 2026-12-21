#pragma once
#include "rattle/decode.h"
#include "gdn_gate.h"
#include "gdn_update.h"
#include "metal_plan.h"

inline vector<A> gdn_inputs(const A& qkv,const A& previous,const A& conv,
                            const A& log_a,const A& a,const A& bias,const A& b){
    using namespace native;
    int n=qkv.shape(0);
    auto prepare=[&](int qk,int values,int width,int history,int channels){
        auto plan=make_shared<Plan>(vector<Dispatch>{program::prepare_prompt(n)},initializer_list<size_t>{});
        return A::make_arrays({{1,n,qk,width},{1,n,qk,width},{1,n,values,width},{history,channels},a.shape(),b.shape()},
            {gbr::float16,gbr::float16,gbr::float16,gbr::float16,gbr::float32,gbr::float16},plan,
            {gbr::contiguous(qkv),gbr::contiguous(previous),conv,log_a,a,bias,b,A(n)});
    };
#include "rattle/gdn_input_layout.inc"
}

inline A gdn_output(const A& y,const A& z,const A& weight){
    using namespace native;
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::gdn_gate(z.shape(0))
    },initializer_list<size_t>{});
    return A(z.shape(),gbr::float16,plan,{gbr::contiguous(y),gbr::contiguous(z),weight});
}

inline vector<A> gdn_update(const A& q,const A& k,const A& v,const A& decay,const A& beta,
                            const A& state,vector<A>* checkpoints=nullptr){
    using namespace native;
    int n=q.shape(1);
    static auto plan=make_shared<Plan>(vector<Dispatch>{
        program::gdn_update()
    },initializer_list<size_t>{});
    bool save=checkpoints!=nullptr;
    vector<A> result;
    auto run_delta=[&](int states,int heads,int width){
        result=A::make_arrays({v.shape(),{states,heads,width,width}},{v.dtype(),state.dtype()},plan,
            {gbr::contiguous(q),gbr::contiguous(k),gbr::contiguous(v),gbr::contiguous(decay),gbr::contiguous(beta),
             gbr::contiguous(state),A(n),A(int(save))});
    };
    auto split_states=[&](int count,int last,unsigned slot,int axis){
        auto states=gbr::split(result.at(slot),count,axis);
        checkpoints->assign(states.begin(),states.begin()+last);
        result.at(slot)=states.at(last);
    };
#include "rattle/delta_layout.inc"
    return result;
}

namespace native {
inline A accepted_history(const A& previous,const A& qkv,int keep){
    auto keep_rows=[&](int begin,int end){return rows(qkv,begin,end);};
    auto combine_rows=[&](int height,int width){
        static auto plan=make_shared<Plan>(vector<Dispatch>{
            program::accepted_history()
        },initializer_list<size_t>{});
        return A({height,width},gbr::float16,plan,{previous,qkv,A(keep)});
    };
#include "rattle/history_rows.inc"
}

inline A recover_state(const A& initial,const A& k,const A& decay,const A& factors,int keep){
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows-1> plans;
    auto plan=row_program(plans,keep,[&]{
        Library lib(rattle::msl::recover_state(keep));
        return program::recover_state(lib.pipeline(rattle::msl::entry::recover_state));
    });
    return A(initial.shape(),gbr::float32,plan,{initial,k,decay,factors});
}

inline vector<A> recurrent(const A& qkv,const A& previous,const A& conv,const A& log_a,
                           const A& a,const A& bias,const A& b,const A& initial,const A& z,const A& weight){
    int n=qkv.shape(0);
    static thread_local array<shared_ptr<Plan>,rattle::model::verification_rows> plans;
    shared_ptr<Plan>* plan=nullptr;
    auto program_slot=[&](unsigned slot){plan=&plans.at(slot);return !*plan;};
    vector<gbr::Shape> shapes;
    vector<gbr::Dtype> types{gbr::float16,gbr::float32,gbr::float16};
    auto base_shapes=[&](int history,int channels,int heads,int width){
        shapes={{history,channels},{1,heads,width,width},z.shape()};
    };
    unsigned rows=n;
    vector<Dispatch> steps;
    optional<Library> lib;
    auto checkpoint_shapes=[&](int length,int factors,int heads,int width,int columns){
        shapes.insert(shapes.end(),{{length,heads,width},{factors,columns},a.shape()});
        types.insert(types.end(),{gbr::float16,gbr::float32,gbr::float32});
    };
    auto prepare_step=[&](size_t length,bool save){
        lib.emplace(rattle::msl::gdn_window(length)+gdn_update_source+gdn_gate_source);
        steps.push_back(program::prepare(length,save));
    };
    auto update_step=[&](bool save){
        steps.push_back(program::recurrent_update(lib->pipeline("gdn_update"),save));
    };
    auto gate_step=[&](size_t length){
        steps.push_back(program::recurrent_gate(lib->pipeline("gdn_gate"),length));
    };
    auto make_plan=[&](size_t q,size_t k,size_t v,size_t y,size_t decay,size_t beta){
        *plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{q,k,v,y,decay,beta});
    };
#include "rattle/recurrent_layout.inc"
    return A::make_arrays(shapes,types,*plan,{qkv,previous,conv,log_a,a,bias,b,initial,z,weight});
}
}
