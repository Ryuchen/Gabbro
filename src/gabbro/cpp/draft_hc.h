#pragma once
#include "hc.h"
#include "metal_projection.h"

namespace native {
// Draft HC rounds the projected activations and each stream contribution
// to FP16. Target HC retains FP32 partials, so the two cannot share its epilogue.
inline pair<A,A> draft_mix(const Weights& w,const string& p,const A& h,bool inject){
    auto streams=hc::grouped_norm(h,w.prepared.at(p+"hc_norm.weight"));
    auto x=mx::reshape(streams,h.shape());
    auto down=project(w,p+"input_mix_weight_down",x);
    auto up=project(w,p+"input_mix_weight_up",hc::activate(down));
    // The final mixer only consumes the first output.
    return hc::combine(x,up,inject?project(w,p+"block_inject_weight",x):down);
}
}
