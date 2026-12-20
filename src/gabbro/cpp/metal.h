#pragma once
#include "rattle/decode.h"
#include "metal_plan.h"

// One group owns the full histogram. The inverse map restores the original
// top-8 order, independently of the order of tokens within an expert.
template<bool Grouped=false>
inline vector<A> route_permutation(const A& flat){
    static auto kernel=native::Library(string("#define GROUPED ")+(Grouped?"1":"0")+R"metal(
    #include <metal_stdlib>
    using namespace metal;
    kernel void route_permutation(device const uint* ids,device const int& count,
        device uint* experts,device uint* tokens,device uint* inverse,
#if GROUPED
        device int* block_meta,device int* block_count,
#endif
        uint e [[thread_index_in_threadgroup]]){
#if !GROUPED
        int block_meta[1],block_count[1];
#endif
)metal"+rattle::route_permutation+R"metal(
    })metal").pipeline("route_permutation");
    int n=int(flat.size());
    static auto plan=[]{
        vector<native::Binding> bindings{native::in(0),native::in(1),native::out(0),native::out(1),native::out(2)};
        if constexpr(Grouped) bindings.insert(bindings.end(),{native::out(3),native::out(4)});
        return make_shared<native::Plan>(vector<native::Dispatch>{
            {kernel,{1,1,1},{256,1,1},std::move(bindings)}
        },initializer_list<size_t>{});
    }();
    vector<gbr::Shape> shapes{{n},{n},{n}};
    vector<gbr::Dtype> types(3,gbr::uint32);
    if constexpr(Grouped){
        // At most one partial block per expert.
        shapes.insert(shapes.end(),{{(n+31)/32+256,3},{1}});
        types.insert(types.end(),{gbr::int32,gbr::int32});
    }
    return A::make_arrays(shapes,types,plan,{gbr::contiguous(flat),A(n)});
}

template<bool Sorted>
inline A combine_routes(const A& out,const A& scores,const vector<A>& layout){
    static auto kernel=native::Library(string("#define SORTED ")+(Sorted?"1":"0")+R"metal(
    #include <metal_stdlib>
    using namespace metal;
    kernel void combine_routes(device const half* values,
#if SORTED
        device const uint* inverse,
#endif
        device const half* scores,device half* result,uint3 thread_position_in_grid [[thread_position_in_grid]]){
)metal"+rattle::combine_routes+R"metal(
    })metal").pipeline("combine_routes");
    int n=scores.shape(0);
    vector<A> inputs={gbr::contiguous(out)};
    vector<native::Binding> bindings={native::in(0)};
    if constexpr(Sorted){
        inputs.push_back(layout[2]);
        bindings.push_back(native::in(1));
    }
    bindings.push_back(native::in(inputs.size()));
    inputs.push_back(scores);
    bindings.push_back(native::out(0));
    auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        {kernel,{2,size_t(n),1},{256,1,1},bindings}
    },initializer_list<size_t>{});
    return A({n,2048},gbr::float16,plan,inputs);
}
