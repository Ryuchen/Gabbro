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

// Hashes only narrow the search. Check every token before proposing a
// continuation, then let the target decide how much of it to commit.
class PromptLookup {
    static constexpr int minimum=16,maximum=64;
    const vector<int>& source;
    unordered_map<uint64_t,vector<int>> ends;
    vector<int> emitted;
    static uint64_t key(const vector<int>& tokens,int end){
        uint64_t code=0;
        for(int i=end-minimum;i<end;i++) code=code*1000003+tokens[i];
        return code;
    }
public:
    explicit PromptLookup(const vector<int>& prompt):source(prompt){}
    void append(int token){emitted.push_back(token);}
    int propose(vector<int>& window,int limit){
        int n=int(emitted.size());
        if(!limit || n<minimum || source.size()<=minimum) return 0;
        if(ends.empty())
            for(int i=minimum;i<int(source.size());i++) ends[key(source,i)].push_back(i);
        auto it=ends.find(key(emitted,n));
        if(it==ends.end()) return 0;
        int best=minimum-1,end=0;
        for(auto pos=it->second.rbegin();pos!=it->second.rend();++pos){
            int length=0;
            while(length<min({maximum,n,*pos}) && emitted[n-1-length]==source[*pos-1-length]) length++;
            if(length>best){best=length;end=*pos;}
            if(best==min(n,maximum)) break;
        }
        if(!end) return 0;
        for(int i=0;i<limit && end+i<int(source.size());i++){
            int candidate=source[end+i];
            if(candidate==248046 || candidate==248044) break;
            window.push_back(candidate);
        }
        return int(window.size())-1;
    }
};
