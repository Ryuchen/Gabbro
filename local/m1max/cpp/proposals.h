#pragma once
#include "model.h"
#include <set>

// Only draft proposals use a shortlist. Target verification always uses all rows.
struct DraftHead {
    vector<int> recent,extra;
    vector<A> cached;
    int credit=0,prefix=0;
    size_t refresh=0;

    explicit DraftHead(const vector<int>& ids):recent(ids){}
    void observe(const vector<int>& ids,int tried){
        recent.insert(recent.end(),ids.begin(),ids.end());
        int accepted=int(ids.size())-1;
        credit=accepted<tried?max(-4,credit-3):min(12,credit+accepted);
    }
    int predict(const Session& session,const A& hidden){
        if(credit<=-3) return mx::argmax(session.predict(hidden,"mtp.")).item<int>();
        auto x=session.mix("mtp.hyper_connection_mixer.",hidden,false).first;
        int n=credit>=6?65536:81920;
        if(prefix!=n || recent.size()>=refresh){
            prefix=n;
            set<int> seen;
            for(size_t i=recent.size();i>0 && i+8192>recent.size() && seen.size()<1024;i--)
                if(recent[i-1]>=prefix) seen.insert(recent[i-1]);
            extra.assign(seen.begin(),seen.end());
            while(extra.size()%8) extra.push_back(extra.back());
            cached.clear();
            if(!extra.empty()){
                A ids(extra.begin(),{int(extra.size())},mx::int32);
                for(string key:{"weight","scales","biases"})
                    cached.push_back(mx::take(session.w.at("language_model.lm_head."+key),ids,0));
            }
            refresh=recent.size()+32;
        }
        auto first=[&](string key){return rows(session.w.at("language_model.lm_head."+key),0,n);};
        auto y=mx::quantized_matmul(x,first("weight"),first("scales"),first("biases"),true,64,6);
        if(!cached.empty()){
            auto z=mx::quantized_matmul(x,cached[0],cached[1],cached[2],true,64,6);
            y=mx::concatenate({y,z},1);
        }
        int id=mx::argmax(y).item<int>();
        return id<n?id:extra.at(id-n);
    }
};

// Estimate useful tokens per second for each verification depth.
// Reprice using this request's recent timings and conditional acceptance rates.
struct DepthPolicy {
    int maximum,rounds=0;
    double cost[4]={.031,.041,.049,.057};
    double hit[3]={3,3,3},seen[3]={4,4,4};

    explicit DepthPolicy(int limit):maximum(limit){}
    int choose() const {
        if(!maximum || rounds==0) return maximum;
        if(rounds%16==0) return 1;
        double best=1/cost[0],tokens=1,prob=1;
        int choice=0;
        for(int i=1;i<=maximum;i++){
            prob*=hit[i-1]/seen[i-1];
            tokens+=prob;
            if(tokens/cost[i]>best){
                best=tokens/cost[i];
                choice=i;
            }
        }
        return choice;
    }
    void record(int tried,int accepted,double elapsed){
        if(rounds++>0) cost[tried]=.8*cost[tried]+.2*clamp(elapsed,.01,.10);
        for(int i=0;i<tried && i<=accepted;i++){
            seen[i]=.88*seen[i]+1;
            hit[i]=.88*hit[i]+(i<accepted);
        }
    }
};
