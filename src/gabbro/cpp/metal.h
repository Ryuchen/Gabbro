#pragma once
#include "metal_plan.h"

// One group owns the full histogram. The inverse map restores the original
// top-8 order, independently of the order of tokens within an expert.
template<bool Grouped=false>
inline vector<A> route_permutation(const A& flat){
    int n=int(flat.size());
    constexpr bool grouped=Grouped;
    auto row_order=[&]{
        static auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
            native::program::route_permutation()
        },initializer_list<size_t>{});
        return A::make_arrays({{n},{n},{n}},vector<gbr::Dtype>(3,gbr::uint32),plan,{gbr::contiguous(flat),A(n)});
    };
    auto block_order=[&](int rows,int fields){
        static auto plan=make_shared<native::Plan>(vector<native::Dispatch>{
            native::program::route_blocks()
        },initializer_list<size_t>{});
        return A::make_arrays({{n},{n},{rows,fields},{1}},{gbr::uint32,gbr::uint32,gbr::int32,gbr::int32},
                              plan,{gbr::contiguous(flat),A(n)});
    };
#include "rattle/route_permutation_layout.inc"
}
