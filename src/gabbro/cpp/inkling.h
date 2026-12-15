#pragma once
#include "model.h"

struct InklingSession {
    const Weights& w;
    struct State {
        optional<A> k,v,attn,mlp,keys,values;
    };
    State cache[48];
    int offset=0;
    explicit InklingSession(const Weights& weights):w(weights){}
    static A bf(const A& x){ return mx::astype(x,mx::bfloat16); }
    static A unit(const A& x){ return mx::fast::rms_norm(fp32(x),nullopt,1e-6f); }
    A norm(const A& x,const string& name) const {
        return bf(mx::fast::rms_norm(x,w.at(name+".weight"),w.epsilon));
    }
    static A cols(const A& x,int lo,int hi){
        return mx::slice(x,{0,lo},{x.shape(0),hi});
    }
    static A part(const A& x,int i){
        return mx::squeeze(mx::slice(x,{0,i,0},{x.shape(0),i+1,x.shape(2)}),1);
    }
    A mix(const vector<A>& blocks,const A& tail,const string& p) const {
        auto sources=blocks;
        sources.push_back(tail);
        auto src=mx::stack(sources,1);
        auto score=mx::matmul(src,mx::transpose(w.at(p+".query")))*A(1.f/48);
        return mx::matmul(mx::swapaxes(mx::softmax(score,1,true),1,2),src);
    }
    A control(const A& x,const A& msg,const string& p,int i) const {
        auto down=mx::reshape(w.at(p+"loop_down"),{8,2304,64});
        auto project=[&](const A& input,int j){
            return mx::matmul(fp32(bf(unit(input))),mx::take(down,A(j),0));
        };
        auto low=bf(project(x,2*i)+project(msg,2*i+1));
        auto gates=mx::tanh(mx::matmul(fp32(low),mx::take(w.at(p+"loop_gain_forget"),A(i),0)));
        return (A(1.f)-cols(gates,2304,4608))*x+cols(gates,0,2304)*msg;
    }
    static A conv(const A& input,const A& taps,optional<A>& state,bool dynamic=false){
        int n=input.shape(0),d=dynamic?1024:input.shape(1);
        auto x=fp32(cols(input,0,d));
        auto window=mx::concatenate({state?*state:mx::zeros({3,d},mx::float32),x},0);
        state=mx::contiguous(rows(window,n,n+3));
        auto kernel=dynamic?taps:mx::transpose(taps);
        auto tap=[&](int i){
            int start=dynamic?3-i:i;
            auto sample=rows(window,start,start+n);
            auto weight=rows(kernel,i,i+1);
            if(!dynamic) return sample*weight;
            auto extra=mx::reshape(fp32(cols(input,d,d+32)),{n,8,4});
            auto coeff=mx::slice(extra,{0,0,i},{n,8,i+1});
            return mx::reshape(mx::reshape(sample,{n,8,128})*(mx::reshape(weight,{8,128})+coeff),{n,d});
        };
        auto sum=tap(0);
        for(int i=1;i<4;i++) sum=sum+tap(i);
        return bf(((dynamic?sum:fp32(bf(sum)))+x)*A(dynamic?1.f/3:1.f/sqrtf(5)));
    }
    A moe(const A& x,const string& p) const {
        int n=x.shape(0);
        auto score=mx::sigmoid(mx::matmul(fp32(x),mx::transpose(w.at(p+"router_weight"))));
        auto ids=cols(mx::argpartition(-(score+w.at(p+"router_bias")),7,1),0,8);
        auto prob=mx::take_along_axis(score,ids,1);
        prob=prob/(mx::sum(prob,1,true)+A(1e-20f))*A(8.f);
        auto expert=[&](const string& name,const A& in){
            auto key=p+"experts."+name;
            auto [group,bits]=w.formats.at(key);
            bool nv=group==16;
            auto out=mx::gather_qmm(in,w.at(key+".weight"),w.at(key+".scales"),
                nv?nullopt:optional<A>(w.at(key+".biases")),nullopt,ids,true,group,bits,nv?"nvfp4":"affine");
            if(nv){
                auto factor=mx::take(w.at(key+".global_scale"),ids,0)*A(1.f/2688);
                if(name=="w2") prob=prob*factor;
                else out=out*bf(mx::reshape(factor,{n,8,1,1}));
            }
            return out;
        };
        auto pair=mx::reshape(expert("w13",mx::reshape(x,{n,1,1,2304})),{n*8*1152,2});
        auto g=fp32(cols(pair,0,1)),u=fp32(cols(pair,1,2));
        auto act=mx::tanh(g/A(4.f))*A(4.f)*mx::sigmoid(g)*(mx::tanh(u/A(25.f))*A(25.f));
        auto y=expert("w2",mx::reshape(bf(act),{n,8,1,1152}));
        return bf(mx::sum(fp32(mx::reshape(y,{n,8,2304}))*mx::expand_dims(prob,2),1));
    }
    A attention(const string& p,const vector<A>& inputs,State& s,bool local) const {
        int n=inputs[0].shape(0);
        auto proj=[&](int i){
            auto key=p+(local?"in_proj":i==0?"q_proj":i==1?"k_proj":"v_proj");
            return w.linear(key,inputs[i]);
        };
        auto fused=proj(0);
        auto kv=[&](bool key,optional<A>& state){
            int start=key?3072:4096;
            auto x=local?cols(inputs.size()==1?fused:proj(key?1:2),start,start+1024):proj(key?1:2);
            return conv(x,w.at(p+(key?"k":"v")+(local?"_conv":"_static")),state,!local);
        };
        auto clip=[](const A& x,const A& scale,float maxnorm){
            auto scaled=fp32(x)*scale;
            auto norm=mx::sqrt(mx::sum(mx::square(scaled),-1,true));
            return bf(scaled*mx::minimum(A(maxnorm)/(norm+A(1e-6f)),A(1.f)));
        };
        int start=local?5120:3072;
        auto q=clip(mx::reshape(cols(fused,0,3072),{n,24,128}),w.at(p+"q_scale"),sqrtf(512));
        auto r=clip(mx::reshape(cols(fused,start,start+384),{n,24,16}),w.at(p+"r_scale"),8);
        if(!local && offset+n>8192){
            auto tau=A(1.f)+A(.1f)*mx::log(mx::maximum(fp32(mx::arange(offset+1,offset+n+1))/A(8192.f),A(1.f)));
            tau=mx::reshape(tau,{n,1,1});
            q=bf(fp32(q)*tau);r=bf(fp32(r)*tau);
        }
        auto k=clip(mx::reshape(kv(true,s.k),{n,8,128}),A(1.f),sqrtf(512));
        auto v=bf(unit(mx::reshape(kv(false,s.v),{n,8,128})));
        auto append=[&](optional<A>& state,const A& x){
            auto all=Cache::append(state,x,0);
            int len=all.shape(0);
            if(local && len>1023)
                state=mx::slice(all,{len-1023,0,0},{len,8,128});
            return all;
        };
        auto keys=append(s.keys,k),values=append(s.values,v);
        int len=keys.shape(0);
        auto distance=mx::reshape(mx::arange(len-n,len),{n,1})-mx::arange(len);
        auto rel=mx::swapaxes(mx::matmul(r,w.at(p+"rel_proj")),0,1);
        auto ix=mx::broadcast_to(mx::clip(distance,A(0),A(1023)),{24,n,len});
        auto bias=mx::take_along_axis(rel,ix,2);
        auto mask=mx::where(distance<A(0),A(-INFINITY),mx::where(distance<A(1024),fp32(bias),A(local?-INFINITY:0.f)));
        auto sink=mx::expand_dims(mx::transpose(cols(fused,start+3456,start+3480)),2);
        auto zero=mx::zeros({1,8,128},mx::bfloat16);
        auto heads=[](const A& x){return mx::expand_dims(mx::swapaxes(x,0,1),0);};
        auto out=mx::fast::scaled_dot_product_attention(heads(q),heads(mx::concatenate({zero,keys},0)),
            heads(mx::concatenate({zero,values},0)),1.f/sqrtf(128),-1,"",mx::expand_dims(mx::concatenate({sink,bf(mask)},2),0));
        auto gate=mx::sigmoid(fp32(cols(fused,start+384,start+3456)));
        return w.linear(p+"o_proj",bf(fp32(mx::reshape(mx::swapaxes(out,1,2),{n,3072}))*gate));
    }
    A forward(const vector<int>& ids,const Vision* vision=nullptr,vector<A>* taps=nullptr){
        if(taps) taps->clear();
        auto h=norm(w.embed(ids),"model.embed_norm");
        if(vision) h=vision->embed(h,offset);
        vector<A> blocks,pre,bank;
        optional<A> entry;
        for(int visit=0;visit<48;visit++){
            if(taps && (visit==5 || visit==23 || visit==41)) taps->push_back(h);
            int i=visit<18?visit:visit<42?6+(visit-6)%12:visit-24;
            if(visit==6){entry=h;pre=blocks;}
            if(visit==18 || visit==30){
                bank.assign(blocks.begin()+pre.size()+1,blocks.end());
                bank.push_back(unit(h));
                h=*entry;blocks=pre;
            }
            auto p="model.layers."+to_string(i)+".";
            bool local=(i+1)%6!=0;
            auto& s=cache[visit];
            optional<A> msg;
            if(visit>=18 && visit<42){
                msg=mix({bank.front()},bank.back(),p+"loop_message");
            }
            auto partial=unit(h);
            auto inputs=i?mix(blocks,partial,p+"attn_input"):mx::expand_dims(h,1);
            vector<A> qkv;
            for(int j=0;j<(local && !msg?1:3);j++){
                auto x=part(inputs,local?0:j);
                if(msg) x=control(x,part(*msg,j),p,j);
                qkv.push_back(norm(x,p+(local?"attn_norm":j==0?"q_input_norm":j==1?"k_input_norm":"v_input_norm")));
            }
            auto attn=attention(p+"attn.",qkv,s,local);
            auto res=fp32(conv(attn,w.at(p+"attn_conv"),s.attn));
            if(i%6==0) blocks.push_back(partial);
            else res=res+fp32(h);
            auto y=part(mix(blocks,unit(res),p+"mlp_input"),0);
            if(msg) y=control(y,part(*msg,3),p,3);
            auto z=moe(norm(y,p+"mlp_norm"),p+"mlp.");
            h=bf(res+fp32(conv(z,w.at(p+"mlp_conv"),s.mlp)));
            if(visit%4==3) mx::async_eval({h});
        }
        offset+=ids.size();
        auto out=norm(part(mix(blocks,unit(h),"model.final_input"),0),"model.norm");
        if(taps) taps->push_back(out);
        mx::eval(out);
        return out;
    }
    A logits(const A& hidden) const {
        auto raw=fp32(w.linear(w.head,hidden));
        return mx::tanh(cols(raw,0,200058)/A(30.f))*A(30.f);
    }
};
