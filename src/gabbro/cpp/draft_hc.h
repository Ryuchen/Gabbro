#pragma once
#include "hc.h"
#include "metal_projection.h"

namespace native {
// Draft HC rounds the projected activations and each stream contribution
// to FP16. Target HC retains FP32 partials, so the two cannot share its epilogue.
inline pair<A,A> draft_mix(const Weights& w,const string& p,const A& h,bool inject){
    auto streams=hc::grouped_norm(h,w.prepared.at(p+"hc_norm.weight"));
    auto x=gbr::reshape(streams,h.shape());
    auto packed=p+"packed_hc";
    if(inject && w.formats.contains(packed)){
        auto [group,bits]=w.formats.at(packed);
        int n=h.shape(0);
        auto plan=make_shared<Plan>(vector<Dispatch>{
            affine_dispatch(8192,260,bits,group,n,{in(0),in(1),in(2),in(3),out(0),out(1)},AffineStore::Pair)
        },initializer_list<size_t>{});
        auto parts=A::make_arrays({{n,256},{n,4}},{gbr::float16,gbr::float16},plan,
            {x,w.at(packed+".weight"),w.at(packed+".scales"),w.at(packed+".biases")});
        return hc::combine(x,project(w,p+"input_mix_weight_up",parts[0]),parts[1]);
    }
    auto down=w.linear(p+"input_mix_weight_down",x,true,true);
    auto up=project(w,p+"input_mix_weight_up",down);
    if(!inject) return {hc::final_mix(x,up),halfval(0)};
    return hc::combine(x,up,project(w,p+"block_inject_weight",x));
}
}
