#pragma once
#include "model.h"

struct DenseSession {
    const Weights& w;
    vector<Cache> layers;
    int offset=0;
    explicit DenseSession(const Weights& weights):w(weights),layers(w.blocks){}
    A norm(const A& x,const string& name) const {
        return mx::fast::rms_norm(x,w.at(name+".weight"),w.epsilon);
    }
    A forward(const vector<int>& ids){
        auto h=w.embed(ids);
        int n=int(ids.size()),d=w.head_dim;
        for(int i=0;i<w.blocks;i++){
            string p="model.layers."+to_string(i)+".";
            auto x=norm(h,p+"input_layernorm");
            auto project=[&](string key,int heads){
                auto name=p+"self_attn."+key+"_proj";
                auto value=w.linear(name,x);
                if(w.arrays.contains(name+".bias")) value=value+w.at(name+".bias");
                auto split=mx::reshape(value,{1,n,heads,d});
                auto norm_name=p+"self_attn."+key+"_norm";
                if(w.arrays.contains(norm_name+".weight")) split=norm(split,norm_name);
                auto result=mx::transpose(split,{0,2,1,3});
                return key=="v"?result:mx::fast::rope(result,d,false,w.theta,1.f,offset);
            };
            auto q=project("q",w.heads);
            auto k=Cache::append(layers[i].keys,project("k",w.kv_heads),2);
            auto v=Cache::append(layers[i].values,project("v",w.kv_heads),2);
            auto attn=mx::fast::scaled_dot_product_attention(q,k,v,1.f/sqrtf(float(d)),-1,n>1?"causal":"");
            auto flat=mx::reshape(mx::transpose(attn,{0,2,1,3}),{n,w.heads*d});
            h=h+w.linear(p+"self_attn.o_proj",flat);
            auto input=norm(h,p+"post_attention_layernorm");
            auto gate=silu(w.linear(p+"mlp.gate_proj",input));
            h=h+w.linear(p+"mlp.down_proj",gate*w.linear(p+"mlp.up_proj",input));
        }
        offset+=n;
        auto tail=norm(rows(h,n-1,n),"model.norm");
        mx::eval(tail);
        return tail;
    }
};
