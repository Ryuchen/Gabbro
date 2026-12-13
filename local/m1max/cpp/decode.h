#pragma once
#include "proposals.h"
#include <random>
#include <numeric>

struct Sampling {
    double temperature=0,top_p=1;
    int top_k=0,depth=3,limit=128,chunk=1024;
    mt19937 rng{random_device{}()};
    int sample(const A& logits){
        if(!temperature) return mx::argmax(logits).item<int>();
        auto x=mx::contiguous(mx::reshape(fp32(logits),{-1}));
        mx::eval(x);
        auto ptr=x.data<float>();
        vector<int> idx(x.size());
        iota(idx.begin(),idx.end(),0);
        int k=top_k?top_k:int(x.size());
        partial_sort(idx.begin(),idx.begin()+k,idx.end(),[&](int a,int b){return ptr[a]>ptr[b];});
        vector<double> prob(k);
        for(int i=0;i<k;i++) prob[i]=exp((ptr[idx[i]]-ptr[idx[0]])/temperature);
        double cutoff=accumulate(prob.begin(),prob.end(),0.)*top_p;
        int n=0;
        do{cutoff-=prob[n++];}while(n<k && cutoff>0);
        return idx[discrete_distribution<int>(prob.begin(),prob.begin()+n)(rng)];
    }
};
struct Stats {
    int generated=0,drafted=0,accepted=0;
    double ttft=0,total=0;
    bool stopped=false;
};

template<class Emit>
Stats generate(const Weights& weights,const vector<int>& prompt,Sampling options,Emit emit){
    Session s(weights);
    Stats stats;
    DraftHead head(prompt);
    auto start=Clock::now();
    auto send_token=[&](int id){
        stats.generated++;
        if(stats.generated==1) stats.ttft=seconds(start);
        stats.stopped=id==248046 || id==248044 || !emit(id);
        return !stats.stopped && stats.generated<options.limit;
    };
    int size=int(prompt.size()),depth=options.temperature?0:options.depth;
    int current=-1;
    optional<A> hidden;
    vector<int> next;
    for(int i=0;i<size;i+=options.chunk){
        int end=min(i+options.chunk,size),n=end-i;
        hidden=s.forward({prompt.begin()+i,prompt.begin()+end});
        mx::eval(*hidden);
        if(end==size){
            current=options.sample(s.predict(rows(*hidden,n-1,n),weights.root));
            if(!send_token(current)){stats.total=seconds(start);return stats;}
        }
        if(depth){
            next.assign(prompt.begin()+i+1,prompt.begin()+min(end+1,size));
            if(end==size) next.push_back(current);
            if(end<size){
                auto d=s.draft(next,*hidden,s.draft_cache,s.draft_offset);
                mx::eval(d);
                s.draft_offset+=n;
            }
        }
    }
    DepthPolicy policy(depth);
    while(stats.generated<options.limit){
        auto cycle=Clock::now();
        int count=min(policy.choose(),options.limit-stats.generated-1);

        vector<int> input{current};
        if(depth){
            // Only confirmed target states enter the persistent draft cache.
            auto d=s.draft(next,*hidden,s.draft_cache,s.draft_offset);
            s.draft_offset+=int(next.size());
            Cache tentative=s.draft_cache;
            for(int j=0;j<count;j++){
                auto tail=rows(d,d.shape(0)-1,d.shape(0));
                int guess=head.predict(s,tail);
                input.push_back(guess);
                if(guess==248046 || guess==248044) break;
                if(j+1<count) d=s.draft({guess},tail,tentative,s.draft_offset+j);
            }
        }
        int prev=s.prev,older=s.older;
        auto target=s.forward(input,input.size()>1);
        auto logits=s.predict(target,weights.root);
        next.clear();
        if(input.size()==1) next.push_back(options.sample(logits));
        else{
            auto ids=mx::argmax(logits,1);
            mx::eval(ids);
            auto predictions=ids.data<uint32_t>();
            for(size_t j=0;j<input.size();j++){
                next.push_back(int(predictions[j]));
                if(j+1==input.size() || next.back()!=input[j+1]) break;
            }
            head.observe(next,int(input.size())-1);
            stats.drafted+=input.size()-1;
            stats.accepted+=next.size()-1;
            s.settle(input,int(next.size()),prev,older);
        }
        policy.record(int(input.size())-1,int(next.size())-1,seconds(cycle));
        hidden=rows(target,0,int(next.size()));
        for(int id:next){
            current=id;
            if(!send_token(id)){stats.total=seconds(start);return stats;}
        }
    }
    stats.total=seconds(start);
    return stats;
}
