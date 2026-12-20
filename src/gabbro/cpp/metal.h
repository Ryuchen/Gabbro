#pragma once
#include "metal_plan.h"

// One group owns the full histogram. The inverse map restores the original
// top-8 order, independently of the order of tokens within an expert.
template<bool Grouped=false>
inline vector<A> route_permutation(const A& flat){
    int n=int(flat.size());
    static auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
        Grouped?native::program::route_blocks():native::program::route_permutation()
    },initializer_list<size_t>{});
    vector<gbr::Shape> shapes{{n},{n}};
    vector<gbr::Dtype> types(2,gbr::uint32);
    if constexpr(Grouped){
        // At most one partial block per expert.
        shapes.insert(shapes.end(),{{(n+31)/32+256,3},{1}});
        types.insert(types.end(),{gbr::int32,gbr::int32});
    }else{
        shapes.push_back({n});
        types.push_back(gbr::uint32);
    }
    return A::make_arrays(shapes,types,plan,{gbr::contiguous(flat),A(n)});
}
