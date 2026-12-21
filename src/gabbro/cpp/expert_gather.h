#pragma once
#include "rattle/decode.h"
#include "prompt_gemm.h"

namespace native {
inline const string expert_sigmoid=rattle::msl::sigmoid;
inline A expert_swiglu(const A& gate,const optional<A>& up=nullopt){
    static auto lib=Library(rattle::msl::expert_swiglu(expert_sigmoid));
    static auto packed=lib.pipeline(rattle::msl::entry::packed_swiglu),separate=lib.pipeline(rattle::msl::entry::shared_swiglu);
    auto shape=gate.shape();
    vector<A> inputs={gbr::contiguous(gate)};
    bool separate_input=up.has_value();
    int columns=gate.shape(-1);
    vector<Dispatch> steps;
    auto element_count=[&]{return gate.size();};
    auto bind_up=[&]{inputs.push_back(gbr::contiguous(*up));};
    auto packed_kernel=[&](size_t rows){steps.push_back(program::swiglu(packed,false,rows));};
    auto separate_kernel=[&](size_t rows){steps.push_back(program::swiglu(separate,true,rows));};
    auto width=[&]{
#include "rattle/expert_activation.inc"
    };
    shape.back()=width();
    auto plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});
    return A(shape,gbr::float16,plan,inputs);
}

inline A combine_routes(const vector<A>& routed,const A& shared,const A& gate){
    static thread_local array<NS::SharedPtr<MTL::ComputePipelineState>,2> pipes;
    auto count=routed.size();
    vector<A> inputs;
    auto bind_expert=[&](unsigned i){inputs.push_back(routed.at(i));};
    auto bind_shared=[&]{inputs.push_back(gbr::contiguous(shared));};
    auto bind_gate=[&]{inputs.push_back(gbr::contiguous(gate));};
    auto combine=[&](bool sorted,unsigned scores,int width){
        auto& kernel=pipes[sorted];
        if(!kernel) kernel=Library(rattle::msl::combine_routes(expert_sigmoid,sorted)).pipeline(rattle::msl::entry::combine_routes);
        int n=routed[scores].shape(0);
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::combine_routes(kernel,sorted,n)
        },initializer_list<size_t>{});
        return A({n,width},gbr::float16,plan,std::move(inputs));
    };
#include "rattle/route_output.inc"
}

// Shared with the D30 vec/prevec kernels. Preserve the order of the two
// contributions to fields split across byte boundaries.
inline const string expert_dot=rattle::msl::expert_dot;

inline int expert_arguments(vector<A>& inputs,const A& x,const A& tokens,const A& packed,const A& scales,
                         const A& biases,const A* ids,const vector<A>* blocks,bool gate){
    bool matrix=blocks!=nullptr;
    int rows=tokens.size(),width=x.shape(-1),columns=packed.shape(1);
    auto bind_input=[&]{inputs.push_back(gbr::contiguous(x));};
    auto bind_ids=[&]{inputs.push_back(*ids);};
    auto bind_packed=[&]{inputs.push_back(packed);};
    auto bind_scales=[&]{inputs.push_back(scales);};
    auto bind_biases=[&]{inputs.push_back(biases);};
    auto bind_layout=[&](int rows,int columns,int k,int span,int parts){
        inputs.push_back(A({rows,columns,k,span,parts}));
    };
    auto bind_block=[&](unsigned i){inputs.push_back(blocks->at(i));};
    auto bind_tokens=[&]{inputs.push_back(tokens);};
#include "rattle/expert_arguments.inc"
}

inline A expert_rows(const A& x,const A& ids,const A& tokens,const A& packed,const A& scales,const A& biases,int bits){
    vector<A> inputs;
    int n=expert_arguments(inputs,x,tokens,packed,scales,biases,&ids,nullptr,false);
    int k=x.shape(-1),rows=ids.size();
    static thread_local map<array<int,4>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[{k,n,bits,int(ids.ndim())}];
    if(!pipe){
        Library lib(rattle::msl::expert_rows(expert_dot,k,n,bits,ids.ndim()));
        pipe=lib.pipeline(rattle::msl::entry::expert_rows);
    }
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::expert_rows(pipe,rows,n)
    },initializer_list<size_t>{});
    auto shape=ids.shape();
    shape.insert(shape.end(),{1,n});
    return A(shape,gbr::float16,plan,std::move(inputs));
}

template<bool Gate=false>
inline A expert_matrix(const A& x,const A& tokens,const vector<A>& blocks,const A& packed,const A& scales,const A& biases,int bits){
    vector<A> inputs;
    int rows=tokens.size(),n=expert_arguments(inputs,x,tokens,packed,scales,biases,nullptr,&blocks,Gate);
    auto grid=gemm_layout(blocks[0].shape(0),n,bits,1);
    static thread_local map<int,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[bits];
    if(!pipe){
        Library lib(rattle::msl::tiled(false,"",true,Gate,expert_sigmoid,rattle::model::routed_group,bits,grid.tile,false,prompt_source));
        pipe=lib.pipeline("prompt_gemm");
    }
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::expert_matrix(pipe,grid.rows,grid.columns,grid.threads)
    },initializer_list<size_t>{});
    return A({rows,1,n},gbr::float16,plan,std::move(inputs));
}
}
