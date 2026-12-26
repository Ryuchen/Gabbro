#pragma once
#include "rattle/decode.h"
#include "metal_plan.h"

namespace native {
// Each row stores 256 signed bytes and eight binary16 scales in half-sized slots.
inline A pack_kv(const A& rows){
    int n=rows.shape(2),packed_width=rattle::rattle_kv_storage(rows.shape(3));
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::kv_pack(n)
    },initializer_list<size_t>{});
    return A({1,2,n,packed_width},gbr::float16,plan,{gbr::contiguous(rows)});
}
}
