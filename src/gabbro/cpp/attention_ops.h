#pragma once
#include "rattle/decode.h"
#include "metal_plan.h"

namespace native {
inline const A& rope_frequencies(){
    constexpr auto& bits=rattle::model::rope_bits;
    static constexpr auto values=bit_cast<array<float,size(bits)>>(bits);
    static const A freq(values.begin(),gbr::Shape{int(values.size())},gbr::float32);
    return freq;
}

template<int Heads=0,int Row=0,int Pitch=0,class... Position>
inline A rms(const A& x,const A& weight,const Position&... start){
    constexpr bool Rotate=sizeof...(start)==1;
    static_assert(sizeof...(start)<=1);
    static_assert(!Rotate || Heads>0);
    static auto kernel=Library(rattle::msl::attention_rms(Rotate,Row,Pitch)).pipeline(rattle::msl::entry::attention_rms);
    static_assert(!Heads || Row>=Heads*Pitch);
    constexpr int heads=Heads,row=Row,pitch=Pitch;
    constexpr bool rotate=Rotate;
    size_t width=weight.size();
    auto shape=x.shape();
    auto rank=[&]{return x.ndim();};
    auto axis=[&](int i){return x.shape(i);};
    auto half_input=[&]{return x.dtype()==gbr::float16;};
    auto invalid_projection=[]{throw invalid_argument("Unexpected head projection shape");};
    auto elements=[&]{return x.size();};
    auto reshape=[&](int h,int n,int w){shape={1,h,n,w};};
    vector<A> inputs;
    auto bind_inputs=[&]{inputs={gbr::contiguous(x),weight};};
    auto bind_position=[&]{inputs.insert(inputs.end(),{rope_frequencies(),start...});};
    auto execute=[&](size_t count,size_t groups,size_t threads){
        auto plan=make_shared<Plan>(vector<Dispatch>{
            program::rms(kernel,Rotate,count,groups,threads)
        },initializer_list<size_t>{});
        return A(shape,gbr::float16,plan,std::move(inputs));
    };
#include "rattle/rms_layout.inc"
}

inline A rope(const A& x,const A& freq,const A& offset,int stride){
    auto plan=make_shared<Plan>(vector<Dispatch>{
        program::rotate_heads(x.shape(2),x.shape(1),x.shape(3))
    },initializer_list<size_t>{});
    return A(x.shape(),gbr::float16,plan,{x,freq,offset,A(stride)});
}

inline A attention_gate(const A& query,const A& attended){
    static thread_local array<shared_ptr<Plan>,4> plans;
    int n=query.shape(0);
    auto plan=row_program(plans,n,[&]{return program::gate_heads(n);});
    return A({n,rattle::model::attention_width},gbr::float16,plan,{query,attended});
}
}
