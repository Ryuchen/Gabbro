#pragma once
#include "rattle/decode.h"
#include "prompt_gemm.h"

namespace native {
inline const string expert_sigmoid=R"msl(

using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U gabbro_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

)msl";
inline A expert_swiglu(const A& gate,const optional<A>& up=nullopt){
    static auto lib=Library("#include <metal_stdlib>\n"+expert_sigmoid+R"msl(
    inline half4 activate(half4 g,half4 u){
        half4 result;
)msl"+rattle::expert_swiglu+R"msl(
        return result;
    }
    kernel void packed_swiglu(device const half4* pair,device half4* result,
                              uint i [[thread_position_in_grid]]){
)msl"+string(rattle::packed_swiglu)+R"msl(
    }
    kernel void shared_swiglu(device const half4* g,device const half4* u,device half4* result,
                              uint i [[thread_position_in_grid]]){
        result[i]=activate(g[i],u[i]);
    })msl");
    static auto packed=lib.pipeline("packed_swiglu"),separate=lib.pipeline("shared_swiglu");
    auto shape=gate.shape();
    shape.back()=512;
    vector<A> inputs={gbr::contiguous(gate)};
    vector<Binding> bindings={in(0)};
    if(up){
        inputs.push_back(gbr::contiguous(*up));
        bindings.push_back(in(1));
    }
    bindings.push_back(out(0));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {up?separate:packed,{gate.size()/gate.shape(-1),1,1},{128,1,1},bindings}
    },initializer_list<size_t>{});
    return A(shape,gbr::float16,plan,inputs);
}

inline A combine_routes(const vector<A>& routed,const A& shared,const A& gate){
    static thread_local array<NS::SharedPtr<MTL::ComputePipelineState>,2> pipes;
    bool sorted=routed.size()==3;
    auto& kernel=pipes[sorted];
    if(!kernel) kernel=Library("#include <metal_stdlib>\n"+expert_sigmoid+"#define SORTED "+to_string(sorted)+R"msl(
    kernel void combine_routes(device const half* values,device const half* scores,
    #if SORTED
        device const uint* inverse,
    #endif
        device const half* shared,device const half* gate,device half* result,
        uint3 thread_position_in_grid [[thread_position_in_grid]]){
    )msl"+rattle::combine_routes+"}").pipeline("combine_routes");
    int n=routed[1].shape(0);
    vector<A> inputs=routed;
    inputs.push_back(gbr::contiguous(shared));
    inputs.push_back(gbr::contiguous(gate));
    vector<Binding> bindings;
    for(size_t i=0;i<inputs.size();++i) bindings.push_back(in(i));
    bindings.push_back(out(0));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {kernel,{2,size_t(n),1},{256,1,1},std::move(bindings)}
    },initializer_list<size_t>{});
    return A({n,2048},gbr::float16,plan,std::move(inputs));
}

// Shared with the D30 vec/prevec kernels. Preserve the order of the two
// contributions to fields split across byte boundaries.
inline const string expert_dot=R"msl(
template<typename F>
METAL_FUNC F subtotal(const thread F* x,uint base,uint width){
    F total=x[base];
    for(uint j=1;j<width;j++) total+=x[base+j];
    return total;
}
template<int bits,int group,typename T,int K,int NA,int NB,typename F>
METAL_FUNC void project(
    const device uint8_t* wa,const device T* sa,const device T* ba,size_t row_a,
    const device uint8_t* wb,const device T* sb,const device T* bb,size_t row_b,
    const device T* input,uint lane,thread F* result,const device T* other=nullptr) {
  constexpr int width=bits==8?8:16;
  constexpr int stride=K*bits/8;
  static_assert(K%(32*width)==0 && group%width==0);
  for(int r=0;r<NA+NB;r++) result[r]=0;
  for(int start=0;start<K;start+=32*width){
    int col=start+int(lane)*width;
    F x[width];
    for(int i=0;i<width;i++){
      if constexpr(metal::is_same<F,float2>::value) x[i]=float2(input[col+i],other[col+i]);
      else x[i]=input[col+i];
    }
    F sum=0;
    F a[width],coeff[20];
)msl"+string(rattle::expert_inputs)+R"msl(
    for(int r=0;r<NA+NB;r++){
      bool first=r<NA;
      auto row=first?row_a+r:row_b+r-NA;
      auto p=(first?wa:wb)+row*stride+col*bits/8;
      auto index=row*(K/group)+col/group;
      float scale=(first?sa:sb)[index],bias=(first?ba:bb)[index];
      F dot=0;
      ushort4 words;
      if constexpr(bits==3) words=ushort4(ushort3(*((const device packed_ushort3*)p)),0);
      if constexpr(bits==4) words=*(const device ushort4*)p;
)msl"+string(rattle::expert_dot)+R"msl(
      result[r]+=scale*dot+sum*bias;
    }
  }
  for(int r=0;r<NA+NB;r++) result[r]=simd_sum(result[r]);
}
)msl";

inline A expert_rows(const A& x,const A& ids,const A& tokens,const A& packed,const A& scales,const A& biases,int bits){
    int k=x.shape(-1),n=packed.shape(1),rows=ids.size();
    static thread_local map<array<int,4>,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[{k,n,bits,int(ids.ndim())}];
    if(!pipe){
        Library lib("#include <metal_stdlib>\nusing namespace metal;\n"+expert_dot+
            "constant constexpr int K="+to_string(k)+",N="+to_string(n)+",BITS="+to_string(bits)+",RANK="+to_string(ids.ndim())+R"msl(;
        kernel void expert_rows(device const half* x,device const uint* ids,device const uchar* w,
            device const half* scales,device const half* biases,device const uint* tokens,device half* y,
            uint3 tile [[threadgroup_position_in_grid]],uint warp [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]){
)msl"+rattle::expert_rows+R"msl(
        })msl");
        pipe=lib.pipeline("expert_rows");
    }
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipe,{size_t(n/8),size_t(rows),1},{64,1,1},{in(0),in(1),in(2),in(3),in(4),in(5),out(0)}}
    },initializer_list<size_t>{});
    auto shape=ids.shape();
    shape.insert(shape.end(),{1,n});
    return A(shape,gbr::float16,plan,{gbr::contiguous(x),ids,packed,scales,biases,tokens});
}

template<bool Gate=false>
inline A expert_matrix(const A& x,const A& tokens,const vector<A>& blocks,const A& packed,const A& scales,const A& biases,int bits){
    int rows=tokens.size(),n=packed.shape(1),k=x.shape(-1);
    if constexpr(Gate) n/=2;
    auto grid=gemm_layout(blocks[0].shape(0),n,bits,1);
    static thread_local map<int,NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    auto& pipe=pipelines[bits];
    if(!pipe){
        string header=Gate?"#include <metal_stdlib>\n#define EXPERT_GATE\n"+expert_sigmoid:"";
        Library lib(header+"#define EXPERTS\n#define GEMM_TILE "+to_string(grid.tile)+"\n#define GROUP 64\n#define SPLIT 0\n#define BITS "+to_string(bits)+"\n"+prompt_source);
        pipe=lib.pipeline("prompt_gemm");
    }
    int layout[]={rows,n,k,k,1};
    auto plan=make_shared<Plan>(vector<Dispatch>{
        {pipe,{grid.columns,grid.rows,1},{grid.threads,1,1},
         {in(0),in(1),in(2),in(3),in(4),in(5),in(6),in(7),out(0)}}
    },initializer_list<size_t>{});
    return A({rows,1,n},gbr::float16,plan,
             {gbr::contiguous(x),packed,scales,biases,A(layout,{5},gbr::int32),blocks[0],blocks[1],tokens});
}
}
