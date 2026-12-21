#pragma once
#include "rattle/decode.h"
#include "affine_rows.h"
#include "quant_tile.h"
#include "prompt_matrix.h"

namespace hc {
inline A activate(const A& down){
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_activate(down.size())
    },initializer_list<size_t>{});
    return A(down.shape(),gbr::float16,plan,{gbr::contiguous(down)});
}
}

namespace native {
struct GemmLayout {
    size_t tile,columns,rows,threads;
};
inline GemmLayout gemm_layout(unsigned m,unsigned n,unsigned bits,unsigned experts){
    auto gemm_schedule=[](unsigned tile,unsigned columns,unsigned rows,unsigned threads){
        return GemmLayout{tile,columns,rows,threads};
    };
#include "rattle/gemm_layout.inc"
}

inline const string prompt_source=string(quant_tile_source)+rattle::msl::prompt_sum;

// Wide 3-16 row products accumulate unrounded affine weights in four
// independent stripes. The tiled path rounds each weight to half.
inline A prompt_matrix(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits){
    int k=x.shape(-1),n=x.size()/k,width=packed.shape(0);
    static thread_local map<pair<int,int>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipeline=pipelines[{group,bits}];
    if(!pipeline) pipeline=Library(rattle::msl::striped(group,bits,prompt_matrix_source)).pipeline("prompt_matrix");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::prompt_matrix(pipeline,n,width)
    },initializer_list<size_t>{});
    auto shape=x.shape();
    shape.back()=width;
    return A(shape,gbr::float16,plan,{x,packed,scales,biases,A(k),A(n)});
}

inline A tiled_gemm(const A& x,const A& weights,int parts,int bits,int group,
                    initializer_list<A> affine={},bool activate=false){
    int k=x.shape(-1),m=x.size()/k,n=weights.shape(0);
    static thread_local map<array<int,5>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto grid=gemm_layout(m,n,bits,0);
    auto& pipe=pipelines[{group,bits,int(parts>1),activate,int(grid.tile)}];
    auto& sum=pipelines[{0,0,0,activate,0}];
    if(!pipe){
        Library lib(rattle::msl::tiled(activate,program::activation,false,false,"",group,bits,grid.tile,parts>1,prompt_source));
        pipe=lib.pipeline("prompt_gemm");
        if(!sum) sum=lib.pipeline(rattle::msl::entry::prompt_sum);
    }
    auto shape=x.shape();
    shape.back()=n;
    vector<A> inputs{x,weights};
    inputs.insert(inputs.end(),affine);
    vector<Dispatch> steps;
    shared_ptr<Plan> plan;
    auto product=[&](int width,bool quantized){
        inputs.emplace_back(initializer_list<int>{m,n,k,width,parts},gbr::int32);
        steps.push_back(program::tiled_product(pipe,quantized,grid.rows,grid.columns,parts,grid.threads));
    };
    auto direct_result=[&]{plan=make_shared<Plan>(std::move(steps),initializer_list<size_t>{});};
    auto reduce_parts=[&](size_t groups,size_t bytes){
        steps.push_back(program::prompt_sum(sum,groups,inputs.size()));
        plan=make_shared<Plan>(std::move(steps),vector<size_t>{0},bytes,true);
    };
#include "rattle/tiled_product.inc"
    return A(shape,gbr::float16,plan,std::move(inputs));
}

inline const string column_source=rattle::msl::column_dot;

inline A dense_projection(const A& x,const A& weight,bool verify=false){
    int k=x.shape(-1),m=x.size()/k,n=weight.shape(0);
    auto weight_rank=[&]{return weight.ndim();};
    auto input_width=[&]{return weight.shape(1);};
    bool half_x=x.dtype()==gbr::float16,single_x=x.dtype()==gbr::float32;
    bool half_w=weight.dtype()==gbr::float16,single_w=weight.dtype()==gbr::float32;
    auto invalid_layout=[]{throw invalid_argument("Unexpected dense projection layout");};
    auto shape=x.shape();
    shape.back()=n;
    auto dtype=gbr::float16;
    auto single_result=[&]{dtype=gbr::float32;};
    auto dense_matrix=[&](int parts,int bits,int group){return tiled_gemm(x,weight,parts,bits,group);};
    auto dispatch=[&](int pipeline,int parts,size_t rows,size_t columns,size_t threads){
        auto type=[](gbr::Dtype t){return t==gbr::float16?"half":"float";};
        static thread_local map<pair<int,int>,array<NS::SharedPtr<MTL::ComputePipelineState>,2>> cache;
        auto& pipes=cache[{int(x.dtype().size()),int(weight.dtype().size())}];
        if(!pipes[0]){
            Library lib(rattle::msl::dense(type(x.dtype()),type(weight.dtype()),type(dtype),column_source));
            pipes={lib.pipeline(rattle::msl::entry::dense_vector),lib.pipeline(rattle::msl::entry::dense_tile)};
        }
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::dense_projection(pipes[pipeline],rows,columns,threads)
        },initializer_list<size_t>{});
        return A(shape,dtype,plan,{x,weight,A({m,n,k,parts})});
    };
#include "rattle/dense_dispatch.inc"
}

inline A prompt_gemm(const A& x,const A& weights,const A& scales,const A& biases,int group,int bits,bool verifying=false,bool activate=false){
    int k=x.shape(-1),m=x.size()/k,n=weights.shape(0);
    auto valid_projection=[&]{return projection_input(x,weights,scales,biases,k,group,bits,false);};
    auto invalid_layout=[]{throw invalid_argument("Unexpected prompt projection layout");};
    auto activated=hc::activate;
    auto striped=[&]{return prompt_matrix(x,weights,scales,biases,group,bits);};
    auto affine=[&]{return affine_rows(x,weights,scales,biases,group,bits,activate);};
    auto tiled=[&](int parts){return tiled_gemm(x,weights,parts,bits,group,{scales,biases},activate);};
#include "rattle/quant_projection.inc"
}
}
