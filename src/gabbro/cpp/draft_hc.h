#pragma once
#include "hc.h"
#include "metal_projection.h"

namespace native {
// Draft HC rounds the projected activations and each stream contribution
// to FP16. Target HC retains FP32 partials, so the two cannot share its epilogue.
inline pair<A,A> draft_mix(const Weights& w,const string& p,const A& h,bool inject){
    auto streams=hc::grouped_norm(h,w.prepared.at(p+"hc_norm.weight"));
    auto x=gbr::reshape(streams,h.shape());
    auto key=p+rattle::model::packed_mix;
    bool packed=w.formats.contains(key);
    auto packed_pair=[&](int width,int columns,int rank,int streams){
        auto [group,bits]=w.formats.at(key);
        int n=h.shape(0);
        auto plan=make_shared<Plan>(vector<Dispatch>{
            affine_dispatch(width,columns,bits,group,n,program::affine_pair,AffineStore::Pair)
        },initializer_list<size_t>{});
        return A::make_arrays({{n,rank},{n,streams}},{gbr::float16,gbr::float16},plan,
            {x,w.at(key+".weight"),w.at(key+".scales"),w.at(key+".biases")});
    };
    auto component=[](const vector<A>& parts,unsigned slot){return parts.at(slot);};
    auto combine_pair=[&](const A& up,const A& injection){return hc::combine(x,up,injection);};
    auto down_active=[&]{return w.linear(p+rattle::model::mix_parts[0],x,true,true);};
    auto up_projection=[&](const A& low){return project(w,p+rattle::model::mix_parts[1],low);};
    auto finish_mix=[&](const A& up){return pair{hc::final_mix(x,up),halfval(0)};};
    auto inject_mix=[&](const A& up){return hc::combine(x,up,project(w,p+rattle::model::mix_parts[2],x));};
#include "rattle/draft_mix.inc"
}
}
