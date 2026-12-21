#pragma once
#include "model.h"
#include "metal_head.h"
#include <set>

// Only draft proposals use a shortlist. Target verification always uses all rows.
struct DraftHead {
    vector<int> recent,extra;
    optional<A> selection;
    unsigned credit=rattle::model::draft_credit;
    int prefix=0,distinct=0,coarse=0;
    int requested=rattle::rattle_draft_vocab(credit,0,0,0);
    size_t refresh=0;

    explicit DraftHead(const vector<int>& ids):recent(ids){}
    void observe(const vector<int>& ids,int tried,bool adapted){
        recent.insert(recent.end(),ids.begin(),ids.end());
        auto in_shortlist=[&](int token){return binary_search(extra.begin(),extra.end(),token);};
        auto invalidate=[&]{refresh=0;};
        auto set_credit=[&](unsigned value){credit=value;};
        auto next_width=[&](unsigned emitted,unsigned target){
#include "rattle/draft_refresh.inc"
        };
        requested=next_width(ids.size(),ids.back());
    }
    void build_selection(int n){
        auto length=recent.size();
        prefix=n;
        set<int> seen;
        auto recent_token=[&](unsigned i){return recent[i];};
        auto insert_token=[&](unsigned token){seen.insert(token);return seen.size();};
        auto publish_tokens=[&]{extra.assign(seen.begin(),seen.end());};
        auto pad_last=[&]{extra.push_back(extra.back());};
        auto save_layout=[&](int width,size_t next,int total){
            distinct=width;
            vector<int> layout{n,total};
            layout.insert(layout.end(),extra.begin(),extra.end());
            selection.emplace(layout.begin(),gbr::Shape{int(layout.size())},gbr::int32);
            refresh=next;
        };
#include "rattle/draft_shortlist.inc"
    }
    A predict(const Session& session,const A& hidden,optional<A>* confidence,optional<A>* prediction=nullptr){
        bool adapted=!session.w.adapters.empty();
        auto length=recent.size();
        bool measure=confidence!=nullptr;
        auto full_projection=[&]{return session.predict(hidden,"mtp.");};
        auto top_draft=native::top_tokens<true>;
        auto measure_confidence=[&](const A& logits,int width){*confidence=native::draft_confidence(logits,width);};
        auto rebuild=[&](int n){build_selection(n);};
        auto mix_native=[&]{
            auto mixed=native::draft_mix(session.w,"mtp.hyper_connection_mixer.",hidden,false).first;
            if(prediction) *prediction=mixed;
            return mixed;
        };
        auto mix_adapted=[&]{return session.mix("mtp.hyper_connection_mixer.",hidden,false).first;};
        auto extra_count=[&]{return extra.size();};
        auto distinct_count=[&]{return distinct;};
        auto coarse_draft=[&](const A& x,int count){
            ++coarse;
            auto candidates=native::coarse_selection(session.w,x);
            return native::draft_head(session.w,x,candidates,count)[1];
        };
        auto project_shortlist=[&](const A& x,int count){return native::draft_head(session.w,x,*selection,count);};
        auto shortlist_item=[](const vector<A>& result,unsigned slot){return result.at(slot);};
#include "rattle/draft_predict.inc"
    }
};

struct DraftEstimates {
    double cost[8]={};
    double hit[7]={},seen[7]={};
    void set_cost(unsigned i,double value){cost[i]=value;}
    void set_rate(unsigned i,double h,double n){hit[i]=h;seen[i]=n;}
    int defaults(bool adaptive,bool reset){
#include "rattle/draft_defaults.inc"
    }
    double cost_at(unsigned i) const {return cost[i];}
    double hits(unsigned i) const {return hit[i];}
    double trials(unsigned i) const {return seen[i];}
    unsigned observe(unsigned depth,unsigned accepted,double elapsed,bool adaptive,unsigned update){
        auto elapsed_time=[&]{return elapsed;};
#include "rattle/draft_observe.inc"
    }
};

struct CompletionPolicy:DraftEstimates {
    int limit,round=0,pause=0,backoff,off=0;
    bool probing=false;
    explicit CompletionPolicy(int maximum):limit(maximum),backoff(defaults(false,false)){}
    int choose(int left){
        probing=false;
        auto measured=[&](unsigned d){return cost[d]!=0;};
        auto start_probe=[&]{probing=true;};
        auto set_pause=[&](unsigned delay){pause=delay;};
        double value[rattle::model::proposal_cost_slots]={};
        auto estimate=[&](unsigned r){return value[r];};
        auto save_cost=[&](unsigned r,double t){value[r]=t;};
#include "rattle/completion_depth.inc"
    }
    bool extend(unsigned depth,double prefix_probability,double expected_tokens) const {
        auto prefix=[&]{return prefix_probability;};
        auto expected=[&]{return expected_tokens;};
#include "rattle/draft_extend.inc"
    }
    void record(unsigned depth,unsigned accepted,double elapsed){
        auto observe_rates=[&](bool update){return observe(depth,accepted,elapsed,false,update);};
        auto record_serial=[&]{++off;};
        auto defer_probe=[&](unsigned delay,unsigned wait){backoff=delay;pause=wait;};
        auto reset_estimates=[&]{backoff=defaults(false,true);};
        auto resume_proposals=[&]{off=0;};
#include "rattle/completion_observe.inc"
        ++round;
    }
};

// Estimate useful tokens per second for each verification depth.
// Reprice using this request's recent timings and conditional acceptance rates.
struct DepthPolicy:DraftEstimates {
    int maximum,rounds=0;
    explicit DepthPolicy(int limit):maximum(limit){defaults(true,false);}
    int choose() const {
#include "rattle/adaptive_depth.inc"
    }
    void record(int tried,int accepted,double elapsed){
        observe(tried,accepted,elapsed,true,rounds++);
    }
};

// Hashes only narrow the search. Check every token before proposing a
// continuation, then let the target decide how much of it to commit.
class PromptLookup {
    struct Index {
        unordered_map<uint64_t,vector<int>> ends;
        unsigned indexed=0;
    };
    const vector<int>& prompt;
    Index original,history;
    vector<int> emitted;
    static uint64_t key(const vector<int>& tokens,unsigned end,unsigned minimum){
        uint64_t code=0;
        auto key_token=[&](unsigned i){return tokens[i];};
        auto finish_key=[&](uint64_t result){code=result;};
#include "rattle/prompt_key.inc"
        return code;
    }
    int match(const vector<int>& source,Index& index,vector<int>& window,int limit){
        auto& [ends,indexed]=index;
        auto mark_indexed=[&](unsigned end){indexed=end;};
        size_t n=emitted.size(),size=source.size();
        auto index_source=[&](unsigned end,unsigned minimum){
            ends[key(source,end,minimum)].push_back(end);
        };
        decltype(ends)::const_iterator it;
        auto find_matches=[&](unsigned minimum){
            it=ends.find(key(emitted,n,minimum));
            return it==ends.end()?0:it->second.size();
        };
        auto candidate=[&](unsigned i){return it->second[i];};
        auto same=[&](unsigned a,unsigned b){return emitted[a]==source[b];};
        auto source_token=[&](unsigned i){return source[i];};
        auto append_token=[&](int id){window.push_back(id);};
#include "rattle/prompt_match.inc"
    }
public:
    explicit PromptLookup(const vector<int>& prompt):prompt(prompt){}
    void append(int token){emitted.push_back(token);}
    int propose(vector<int>& window,int limit,int& history_drafted){
        int count=match(prompt,original,window,limit);
        if(count) return count;
        count=match(emitted,history,window,limit);
        history_drafted+=count;
        return count;
    }
};
