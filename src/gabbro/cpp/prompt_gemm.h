#pragma once
#include "rattle/decode.h"
#include "affine_rows.h"
#include "quant_tile.h"
#include "prompt_matrix.h"

namespace hc {
inline A activate(const A& down){
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        native::program::hc_activate(down.size()/256)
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

inline const string prompt_source=string(quant_tile_source)+R"msl(
inline half finish_sum(half x){
#ifdef HC_ACTIVATE
    return hc_epilogue(x);
#else
    return x;
#endif
}
kernel void prompt_sum(device const float* partials,constant Dims& d,
    device half* y,uint i [[thread_position_in_grid]]){
)msl"+string(rattle::prompt_sum)+R"msl(
}
)msl";

// Wide 3-16 row products accumulate unrounded affine weights in four
// independent stripes. The tiled path rounds each weight to half.
inline A prompt_matrix(const A& x,const A& packed,const A& scales,const A& biases,int group,int bits){
    int k=x.shape(-1),n=x.size()/k,width=packed.shape(0);
    static thread_local map<pair<int,int>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipeline=pipelines[{group,bits}];
    if(!pipeline) pipeline=Library("#define GROUP "+to_string(group)+"\n#define BITS "+to_string(bits)+"\n"+prompt_matrix_source).pipeline("prompt_matrix");
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipeline,{size_t(width/8),size_t((n+7)/8),1},{128,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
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
        string prefix=activate?string("#define HC_ACTIVATE\n")+program::activation:"";
        Library lib(prefix+"#define GROUP "+to_string(group)+"\n#define BITS "+to_string(bits)+
                    "\n#define GEMM_TILE "+to_string(grid.tile)+"\n#define SPLIT "+to_string(int(parts>1))+"\n"+prompt_source);
        pipe=lib.pipeline("prompt_gemm");
        if(!sum) sum=lib.pipeline("prompt_sum");
    }
    int layout[]={m,n,k,bits==16?k/parts/16*16:k/parts,parts};
    A dims(layout,{5},gbr::int32);
    auto shape=x.shape();
    shape.back()=n;
    vector<A> inputs{x,weights};
    inputs.insert(inputs.end(),affine);
    inputs.push_back(dims);
    vector<Binding> bindings;
    for(size_t i=0;i<inputs.size();i++) bindings.push_back(in(i));
    bindings.push_back(parts==1?out(0):tmp(0));
    vector<Dispatch> program{{pipe,{grid.columns,grid.rows,size_t(parts)},{grid.threads,1,1},std::move(bindings)}};
    if(parts==1) return A(shape,gbr::float16,make_shared<Plan>(std::move(program),initializer_list<size_t>{}),inputs);
    size_t count=size_t(m)*n;
    program.push_back({sum,{(count+255)/256,1,1},{256,1,1},{tmp(0),in(inputs.size()-1),out(0)}});
    auto plan=make_shared<Plan>(std::move(program),vector<size_t>{0},count*parts*sizeof(float),true);
    return A(shape,gbr::float16,plan,std::move(inputs));
}

inline int dense_parts(unsigned m,unsigned n,unsigned k){
    return rattle::rattle_dense_parts(unsigned(m), unsigned(n), unsigned(k));
}

inline const string column_source=R"msl(
#include <metal_stdlib>
using namespace metal;
template<typename X,typename W>
inline float column_dot(device const X* x,device const W* w,uint k,uint m,
                        uint lane,uint warp,threadgroup float* partial){
    constexpr uint count=sizeof(X)==2 && metal::is_same<W,half>::value?8:4;
    float result;
)msl"+string(rattle::column_dot)+R"msl(
    return result;
}
)msl";

inline A dense_projection(const A& x,const A& weight,bool verify=false){
    int k=x.shape(-1),m=x.size()/k,n=weight.shape(0);
    if(weight.ndim()!=2 || weight.shape(1)!=k ||
       (x.dtype()!=gbr::float16 && x.dtype()!=gbr::float32) ||
       (weight.dtype()!=gbr::float16 && weight.dtype()!=gbr::float32))
        throw invalid_argument("Unexpected dense projection layout");
    auto shape=x.shape();
    shape.back()=n;
    auto dtype=x.dtype()==gbr::float32 || weight.dtype()==gbr::float32?gbr::float32:gbr::float16;
    if(!verify && m>1 && n>1 && dtype==gbr::float16 && k%16==0)
        return tiled_gemm(x,weight,dense_parts(m,n,k),16,0);
    auto type=[](gbr::Dtype t){return t==gbr::float16?"half":"float";};
    static thread_local map<string,array<NS::SharedPtr<MTL::ComputePipelineState>,2>> cache;
    string source=string("#define Input ")+type(x.dtype())+"\n#define Weight "+type(weight.dtype())+
                  "\n#define Result "+type(dtype)+"\n";
    auto& pipes=cache[source];
    if(!pipes[0]){
        Library lib(source+column_source+R"msl(
        #include <metal_simdgroup_matrix>
        kernel void dense_vector(device const Input* x,device const Weight* w,constant uint4& d,
            device Result* out,uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
            uint warp [[simdgroup_index_in_threadgroup]]){
        )msl"+string(rattle::dense_vector)+R"msl(
        }
        kernel void dense_tile(device const Input* x,device const Weight* w,constant uint4& d,
            device Result* out,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
        )msl"+string(rattle::dense_tile)+R"msl(
        })msl");
        pipes={lib.pipeline("dense_vector"),lib.pipeline("dense_tile")};
    }
    auto dispatch=[&](int pipeline,int parts,size_t tile,size_t threads){
        auto plan=make_shared<Plan>(vector<Dispatch>{
            {pipes[pipeline],{(n+tile-1)/tile,(m+tile-1)/tile,1},{threads,1,1},{in(0),in(1),in(2),out(0)}}
        },initializer_list<size_t>{});
        return A(shape,dtype,plan,{x,weight,A({m,n,k,parts})});
    };
    auto dense_vector=[&](int outputs,int threads){return dispatch(0,outputs,1,threads);};
    auto dense_tile=[&](int parts){return dispatch(1,parts,8,32);};
#include "rattle/dense_dispatch.inc"
}

inline A prompt_gemm(const A& x,const A& weights,const A& scales,const A& biases,int group,int bits,bool verifying=false,bool activate=false){
    int k=x.shape(-1),m=x.size()/k,n=weights.shape(0);
    if((group!=32 && group!=64 && group!=128) || bits<2 || bits>8 || bits==7 ||
       x.dtype()!=gbr::float16 || k%group || weights.shape()!=gbr::Shape{n,k*bits/32} ||
       weights.dtype()!=gbr::uint32 || scales.dtype()!=gbr::float16 || biases.dtype()!=gbr::float16 ||
       scales.shape()!=gbr::Shape{n,k/group} || biases.shape()!=scales.shape())
        throw invalid_argument("Unexpected prompt projection layout");
    auto finish=[&](A y){return activate?hc::activate(y):y;};
    auto striped=[&]{return finish(prompt_matrix(x,weights,scales,biases,group,bits));};
    auto affine=[&]{return affine_rows(x,weights,scales,biases,group,bits,activate);};
    auto tiled=[&](int parts){return tiled_gemm(x,weights,parts,bits,group,{scales,biases},activate);};
#include "rattle/quant_projection.inc"
}
}
