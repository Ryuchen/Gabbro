#pragma once
#include "inkling.h"

struct InklingDraft {
    const Weights& w;
    optional<A> keys[3],values[3],last;
    int offset=0;
    explicit InklingDraft(const Weights& weights):w(weights){}
    const A& at(const string& key) const {return w.at("draft."+key);}
    A norm(const A& x,const string& name) const {
        return mx::fast::rms_norm(x,at(name+".weight"),w.epsilon);
    }
    static A heads(const A& x,int count){
        return mx::swapaxes(mx::reshape(x,{1,-1,count,128}),1,2);
    }
    static A rope(const A& x,int pos){
        return mx::fast::rope(x,128,false,1000000.f,1.f,pos);
    }
    void commit(const vector<A>& taps){
        auto src=fp32(mx::stack(taps,1));
        auto alpha=InklingSession::bf(mx::softmax(fp32(at("fuse_weight")),1,true));
        auto mix=[&](int i,const string& name){
            auto coeff=mx::reshape(fp32(rows(alpha,i,i+1)),{1,4,1});
            return InklingSession::bf(norm(mx::sum(src*coeff,1),name+".dflare_norm"));
        };
        vector<A> ready;
        for(int i=0;i<3;i++){
            string p="layers."+to_string(i);
            auto x=mix(i,p);
            auto k=w.linear("draft."+p+".self_attn.k_proj_ctx",x);
            auto v=w.linear("draft."+p+".self_attn.v_proj_ctx",x);
            auto rotated=rope(norm(heads(k,8),p+".self_attn.k_norm_ctx"),offset);
            auto append=[&](optional<A>& state,const A& a){
                auto all=Cache::append(state,a,2);
                int n=all.shape(2);
                if(i!=1 && n>1024) state=mx::slice(all,{0,0,n-1024,0},{1,8,n,128});
                ready.push_back(*state);
            };
            append(keys[i],rotated);append(values[i],heads(v,8));
        }
        offset+=src.shape(0);
        last=rows(mix(3,"markov_head"),src.shape(0)-1,src.shape(0));
        ready.push_back(*last);
        mx::eval(ready);
    }
    vector<int> propose(int anchor,int depth) const {
        auto embed=mx::fast::rms_norm(w.embed({anchor}),w.at("model.embed_norm.weight"),w.epsilon);
        auto h=mx::concatenate({embed,mx::broadcast_to(at("mask_embed"),{7,2304})},0);
        for(int i=0;i<3;i++){
            string p="layers."+to_string(i)+".";
            auto x=norm(h,p+"input_layernorm");
            auto linear=[&](string key,const A& input){return w.linear("draft."+p+key,input);};
            auto q=rope(norm(heads(linear("self_attn.q_proj",x),24),p+"self_attn.q_norm"),offset);
            auto k=rope(norm(heads(linear("self_attn.k_proj",x),8),p+"self_attn.k_norm"),offset);
            auto v=heads(linear("self_attn.v_proj",x),8);
            auto out=mx::fast::scaled_dot_product_attention(q,mx::concatenate({*keys[i],k},2),
                mx::concatenate({*values[i],v},2),1.f/sqrtf(128));
            h=h+linear("self_attn.o_proj",mx::reshape(mx::swapaxes(out,1,2),{8,3072}));
            x=norm(h,p+"post_attention_layernorm");
            h=h+linear("mlp.down_proj",silu(linear("mlp.gate_proj",x))*linear("mlp.up_proj",x));
        }
        auto hidden=norm(rows(h,1,depth+1),"norm");
        auto state=mx::zeros({1,256},mx::bfloat16);
        vector<int> draft;
        for(int i=0;i<depth;i++){
            auto prev=rows(at("markov_head.markov_w1.weight"),anchor,anchor+1);
            auto row=rows(hidden,i,i+1);
            auto input=mx::concatenate({state,prev,row,*last},1);
            auto rnn=fp32(w.linear("draft.markov_head.rnn_proj",input)+at("markov_head.rnn_proj.bias"));
            auto split=mx::split(rnn,3,1);
            auto gate=InklingSession::bf(mx::sigmoid(split[0]));
            state=gate*state+(A(1.f,mx::bfloat16)-gate)*InklingSession::bf(mx::tanh(split[1]));
            auto latent=InklingSession::bf(mx::tanh(split[2]));
            auto bias=w.linear("draft.markov_head.hidden_out",latent)+at("markov_head.hidden_out.bias");
            auto score=fp32(w.linear(w.head,row))+fp32(w.linear(w.head,bias));
            anchor=mx::argmax(InklingSession::cols(score,0,200058)).item<int>();
            draft.push_back(anchor);
        }
        return draft;
    }
};
