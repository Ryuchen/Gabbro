#pragma once
#include "model.h"
#include "metal_head.h"
#include <set>

// Only draft proposals use a shortlist. Target verification always uses all rows.
struct DraftHead {
    vector<int> recent,extra;
    optional<A> selection;
    unsigned credit=4;
    int prefix=0;
    int requested=rattle::rattle_draft_vocab(credit,0,0,0);
    size_t refresh=0;

    explicit DraftHead(const vector<int>& ids):recent(ids){}
    void observe(const vector<int>& ids,int tried,bool adapted){
        recent.insert(recent.end(),ids.begin(),ids.end());
        int accepted=int(ids.size())-1;
        bool rejected=accepted<tried;
        credit=rattle::rattle_draft_credit(credit,accepted,tried);
        requested=rattle::rattle_draft_vocab(credit,adapted,rejected,ids.back());
        if(rejected && ids.back()>=requested && !binary_search(extra.begin(),extra.end(),ids.back()))
            refresh=0;
    }
    A predict(const Session& session,const A& hidden){
        if(requested==248320 && !session.w.adapters.empty()) return native::top_tokens<true>(session.predict(hidden,"mtp."));
        int n=requested;
        if(prefix!=n || recent.size()>=refresh){
            prefix=n;
            set<int> seen;
            for(size_t i=recent.size();i>0 && i+8192>recent.size() && seen.size()<1024;i--)
                if(recent[i-1]>=prefix && recent[i-1]<248320) seen.insert(recent[i-1]);
            extra.assign(seen.begin(),seen.end());
            while(extra.size()%8) extra.push_back(extra.back());
            vector<int> layout{n,n+int(extra.size())};
            layout.insert(layout.end(),extra.begin(),extra.end());
            selection.emplace(layout.begin(),gbr::Shape{int(layout.size())},gbr::int32);
            refresh=recent.size()+32;
        }
        auto x=session.w.adapters.empty()?native::draft_mix(session.w,"mtp.hyper_connection_mixer.",hidden,false).first:
            session.mix("mtp.hyper_connection_mixer.",hidden,false).first;
        auto result=native::draft_head(session.w,x,*selection,n+int(extra.size()));
        return result[1];
    }
};

struct CompletionPolicy {
    int limit,round=0,pause=0,backoff=24,off=0;
    double cost[4]={};
    double hit[3]={3,3,3},seen[3]={4,4,4};
    bool probing=false;
    explicit CompletionPolicy(int maximum):limit(maximum){}
    int choose(int left){
        probing=false;
        bool paused=pause>0;
        auto measured=[&](unsigned d){return cost[d]!=0;};
        auto start_probe=[&]{probing=true;};
        auto consume_pause=[&]{--pause;};
        auto pause_proposals=[&]{pause=backoff-1;};
        double value[33]={},best=0,survive=0,failed=0;
        auto serial=[&](unsigned r){best=cost[0]+value[r-1];survive=1;failed=0;};
        auto cheaper=[&](unsigned r,unsigned d){
            double p=hit[d-1]/seen[d-1];
            failed+=survive*(1-p)*value[r-d];
            survive*=p;
            double t=cost[d]+failed+survive*value[r-d-1];
            if(t>=best) return false;
            best=t;
            return true;
        };
        auto save_cost=[&](unsigned r){value[r]=best;};
#include "rattle/completion_depth.inc"
    }
    void record(unsigned depth,unsigned accepted,double elapsed,bool lookup){
        if(lookup) return;
        auto update_cost=[&](unsigned d){
            bool first=!cost[d];
            if(first) cost[d]=elapsed;
            else cost[d]+=.15*(std::clamp(elapsed,.65*cost[d],1.45*cost[d])-cost[d]);
            return first;
        };
        auto record_serial=[&]{++off;};
        auto defer_probe=[&](unsigned delay){backoff=delay;pause=backoff-1;};
        auto reset_estimates=[&]{
            for(int j=0;j<3;j++){hit[j]=1.5;seen[j]=2;}
            backoff=24;
        };
        auto resume_proposals=[&]{off=0;};
        auto update_rate=[&](unsigned i,unsigned success){
            hit[i]=hit[i]*.90+success;
            seen[i]=seen[i]*.90+1;
        };
        auto observe=[&]{
#include "rattle/completion_observe.inc"
        };
        observe();
        ++round;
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
        double best=1/cost[0],tokens=1,prob=1;
        auto faster=[&](unsigned i){
            prob*=hit[i-1]/seen[i-1];
            tokens+=prob;
            if(tokens/cost[i]<=best) return false;
            best=tokens/cost[i];
            return true;
        };
#include "rattle/adaptive_depth.inc"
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
    static constexpr int minimum=16;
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
        auto size=source.size(),count=it->second.size();
        auto candidate=[&](unsigned i){return it->second[i];};
        auto same=[&](unsigned a,unsigned b){return emitted[a]==source[b];};
        auto source_token=[&](unsigned i){return source[i];};
        auto append_token=[&](int id){window.push_back(id);};
#include "rattle/prompt_match.inc"
    }
};
