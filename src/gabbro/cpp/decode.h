#pragma once
#include "proposals.h"
#include "dflash.h"
#include "prefix.h"
#include "metal_head.h"
#include <random>
#include <numeric>

struct Cancelled {};

struct Sampling {
    function<void()> poll;
    double burst_seconds=0;
    static double burst_limit(const string& mode){
        if(mode=="off") return 0;
        if(mode=="light") return .05;
        if(mode=="balanced") return .1;
        if(mode=="aggressive") return .2;
        throw invalid_argument("Invalid burst_decode_mode");
    }
    string burst="off";
    double warm_interval=0;
    int warm_window=30;
    int thinking_default=-1,thinking_budget=-1;
    string flash_path;
    bool dflash=false;
    const FlashWeights* flash_weights=nullptr;
    string strategy="cost";
    double temperature=0,top_p=1,min_p=0,presence=0,frequency=0,repetition=1;
    unordered_map<int,int> counts;
    unordered_map<int,double> bias;
    bool adjusted() const {return presence || frequency || repetition!=1 || !bias.empty();}

    function<int(const float*,int)> constrain;
    function<void(const float*,int,int)> report;
    bool packed_kv=false;
    bool adaptive=true,store_prefix=true,cost_aware=false;
    int top_k=0,depth=3,limit=128,chunk=1024;
    mt19937 rng{random_device{}()};
    bool greedy() const {return !temperature && !adjusted() && !constrain && !report;}
    int sample(const A& logits){
        if(greedy()) return native::top_tokens(logits).item<uint32_t>();
        auto values=native::token_scores(logits);
        return sample_scores(values);
    }
    int sample_scores(vector<float>& values){
        int width=int(values.size());
        auto ptr=values.data();
        auto apply_bias=[&]{
            for(auto [token,weight]:bias) values.at(token)+=weight;
        };
        auto apply_penalties=[&]{
            for(auto [token,count]:counts){
                auto& value=values.at(token);
                value=value<0?value*repetition:value/repetition;
                value-=presence+count*frequency;
            }
        };
        auto report_token=[&](int id){
            if(report) report(ptr,width,id);
            return id;
        };
        bool close=thinking_budget==0,constrained=bool(constrain),deterministic=!temperature,trim=min_p>0;
        unsigned top_k=this->top_k;
        auto constrained_token=[&]{return constrain(ptr,width);};
        auto maximum=[&]{return int(max_element(ptr,ptr+width)-ptr);};
        vector<int> idx;
        vector<double> prob;
        auto rank_candidates=[&](unsigned k){
            idx.resize(width);
            iota(idx.begin(),idx.end(),0);
            partial_sort(idx.begin(),idx.begin()+k,idx.end(),[&](int a,int b){return ptr[a]>ptr[b];});
            prob.resize(k);
            for(unsigned i=0;i<k;i++) prob[i]=exp((ptr[idx[i]]-ptr[idx[0]])/temperature);
        };
        auto below_min=[&](unsigned i){return prob[i]<min_p;};
        double cutoff=0;
        auto begin_cutoff=[&](unsigned k){cutoff=accumulate(prob.begin(),prob.begin()+k,0.)*top_p;};
        auto subtract_mass=[&](unsigned i){cutoff-=prob[i];return cutoff>0;};
        auto normalize=[&](unsigned n){
            double mass=accumulate(prob.begin(),prob.begin()+n,0.);
            for(unsigned i=0;i<n-1;i++) prob[i]/=mass;
            partial_sum(prob.begin(),prob.begin()+n-1,prob.begin());
        };
        double draw=0;
        auto draw_uniform=[&]{draw=uniform_real_distribution<double>{}(rng);};
        auto before_cut=[&](unsigned i){return draw<prob[i];};
        auto candidate=[&](unsigned i){return idx[i];};
#include "rattle/sample_token.inc"
    }
    int confirm(int id){
        bool limited=thinking_budget>0,adjusted=this->adjusted();
        auto clear_budget=[&]{thinking_budget=-1;};
        auto consume_budget=[&]{thinking_budget--;};
        auto count_token=[&](int token){counts[token]++;};
#include "rattle/confirm_token.inc"
    }
    unsigned generation_window(const vector<int>& input,const optional<A>& logits,vector<int>& next){
        unsigned rows=input.size();
        bool scores=bool(logits);
        vector<float> values;
        if(scores) gbr::eval(*logits);
        auto exhausted=[&]{return thinking_budget==0;};
        auto sample_row=[&](unsigned row){
            size_t width=logits->size()/rows;
            auto begin=logits->data<__fp16>()+row*width;
            values.assign(begin,begin+width);
            next.push_back(sample_scores(values));
        };
        auto replace_token=[&](unsigned row,int id){next[row]=id;};
        auto confirm_row=[&](unsigned row){return confirm(next[row]);};
        auto matches_draft=[&](unsigned consumed,int drawn){
            return rattle::verify(rows,consumed,drawn,input.data());
        };
#include "rattle/generation_window.inc"
    }
};
struct Stats {
    bool external_draft=false;
    int cached=0,hot_hits=0,overlaps=0;

    int captures=0,replays=0,fused=0;
    int generated=0,drafted=0,accepted=0;
    int lookup_drafted=0,lookup_accepted=0,radix_rows=0;
    double ttft=0,total=0;
    int rounds[4]={};
    double draft_s=0,verify_s=0;
    string timing_fields() const {
        return string("\"dflash_active\":")+(external_draft?"true,":"false,")+"\"drafted\":"+to_string(drafted)+",\"accepted\":"+to_string(accepted)+
            ",\"draft_wall_ms\":"+to_string(draft_s*1000)+",\"verify_wall_ms\":"+to_string(verify_s*1000)+
            ",\"depth_counts\":["+to_string(rounds[0])+","+to_string(rounds[1])+","+
            to_string(rounds[2])+","+to_string(rounds[3])+"]";
    }
    bool stopped=false;
};

template<class Emit>
Stats generate(const Weights& weights,const vector<int>& prompt,Sampling options,Emit emit,const Vision* vision=nullptr,Prefix* prefix=nullptr,DraftProjection* accelerator=nullptr){
    Session s(weights);
    s.packed_kv=options.packed_kv;
    // Existing prefix snapshots are FP16 and cannot seed packed attention.
    if(s.packed_kv) prefix=nullptr;
    optional<FlashDraft> flash;
    if(options.flash_weights){
        flash.emplace(*options.flash_weights);
        s.capture_flash=true;
        prefix=nullptr;
        accelerator=nullptr;
    }
    s.accelerator=accelerator;
    s.prompt_length=int(prompt.size());
    s.vision=vision;
    Stats stats;
    stats.external_draft=flash.has_value();
    DraftHead head(prompt);
    PromptLookup lookup(prompt);
    auto start=Clock::now();
    auto send_token=[&](int id){
        stats.captures=s.captures;stats.replays=s.replays;stats.fused=s.fused;
        stats.radix_rows=s.radix_rows;
        stats.hot_hits=s.hot_hits;stats.overlaps=s.overlaps;

        stats.generated++;
        if(stats.generated==1) stats.ttft=seconds(start);
        lookup.append(id);
        auto action=rattle::delivery(id,stats.generated,options.limit,emit);
        stats.stopped=action==0;
        return action==2;
    };
    int size=int(prompt.size()),depth=options.constrain?0:options.depth;
    bool use_cost=options.cost_aware && options.adaptive && depth;
    s.shared_expert=use_cost && accelerator && ane::ane_fw_events_available();
    int current=-1;
    optional<A> hidden;
    vector<int> next;
    if(prefix && !vision) hidden=prefix->restore(s,prompt,depth>0);
    stats.cached=s.offset;
    auto prefill=[&](unsigned size,unsigned chunk,unsigned cached){
        bool store=prefix && options.store_prefix && !vision,mtp=depth && !flash,external=bool(flash);
        auto forward_prompt=[&](unsigned begin,unsigned end){
            if(options.poll) options.poll();
            MemoryBudget::current().check("Prefill");
            hidden=s.forward({prompt.begin()+begin,prompt.begin()+end});
            gbr::eval(*hidden);
        };
        auto commit_prompt=[&](int n){flash->commit(s.flash_layers,n);};
        auto save_prompt=[&]{prefix->save(s,prompt,*hidden,depth>0);};
        auto first_token=[&]{
            int n=hidden->shape(0);
            current=options.confirm(options.thinking_budget==0 && !options.report?248069:options.sample(s.predict(rows(*hidden,n-1,n),weights.root)));
            return send_token(current);
        };
        auto seed_draft=[&](unsigned end){
            rattle::Range range;
            bool exact=rattle::resume(size,end,s.draft_offset,range);
            next.assign(prompt.begin()+range.begin,prompt.begin()+range.end);
            if(exact) next.push_back(current);
            else{
                gbr::eval(s.draft(next,*hidden,s.draft_cache,s.draft_offset));
                s.draft_offset=end;
            }
        };
#include "rattle/prefill.inc"
    };
    if(!prefill(size,options.chunk,stats.cached)){stats.total=seconds(start);return stats;}
    // The buffer pool is shared across requests. Leave room for recycled decode
    // buffers after prefill and restore the caller's limit even on cancellation.
    struct DecodeCache {
        size_t previous=gbr::set_cache_limit(min(MemoryBudget::current().remaining(),size_t(1280)<<20));
        ~DecodeCache(){gbr::set_cache_limit(previous);}
    } cache;
    DepthPolicy policy(depth);
    CompletionPolicy budget(depth);
    vector<int> delayed;
    vector<A> states;
    auto burst_start=Clock::now();
    int steps=0;
    while(stats.generated<options.limit){
        MemoryBudget::current().check("Decode");
        if(options.poll && (!steps || steps>=64 || seconds(burst_start)>=options.burst_seconds)){
            options.poll();
            burst_start=Clock::now();
            steps=0;
        }
        steps++;
        auto cycle=Clock::now();
        auto cost_depth=[&](int left){return budget.choose(left);};
        auto adaptive_depth=[&]{return policy.choose();};
        auto available_depth=[&](int limit){return native::verification_depth(s.offset,limit);};
        vector<int> input{current};
        auto proposal_window=[&](unsigned requested,unsigned available,bool vision){
            bool cost=use_cost,external=bool(flash),paused=budget.pause!=0,pending=!states.empty();
            auto stop_flash=[&]{
                s.capture_flash=false;
                flash.reset();
                depth=0;
                use_cost=false;
                policy=DepthPolicy(0);
            };
            auto propose_flash=[&](int count){flash->propose(weights,input,count);};
            auto lookup_prompt=[&](int limit){return unsigned(lookup.propose(input,limit));};
            auto defer_draft=[&]{
                delayed.insert(delayed.end(),next.begin(),next.end());
                states.push_back(*hidden);
            };
            auto merge_draft=[&]{
                delayed.insert(delayed.end(),next.begin(),next.end());
                next.swap(delayed);
                delayed.clear();
                if(s.draft_offset+int(next.size())!=s.offset)throw runtime_error("draft alignment");
            };
            auto run_mtp=[&](unsigned count,unsigned proposed){
                // Speculative rows beyond draft_offset are overwritten before attention reads them.
                auto d=s.draft(next,*hidden,s.draft_cache,s.draft_offset,states);
                states.clear();
                s.draft_offset+=int(next.size());
                auto publish_draft=[&]{gbr::async_eval({d});};
                vector<A> guesses;
                guesses.reserve(count);
                auto queue_draft=[&](unsigned index){
                    if(index) d=s.draft_rows(guesses.back(),d,s.draft_cache,s.draft_offset+index-1);
                    else d=rows(d,d.shape(0)-1,d.shape(0));
                    guesses.push_back(head.predict(s,d));
                };
                auto evaluate_drafts=[&]{gbr::eval(guesses);};
                auto read_draft=[&](unsigned index){
                    int token=guesses.at(index).data<int>()[0];
                    input.push_back(token);
                    return token;
                };
#include "rattle/draft_chain.inc"
            };
#include "rattle/proposal_window.inc"
        };
        auto propose_tokens=[&](unsigned requested,unsigned available){
            return proposal_window(requested,available,vision!=nullptr);
        };
        double draft_time;
        int prev;
        optional<A> target;
        optional<A> scores;
        auto target_rows=[&]{
            draft_time=seconds(cycle);
            stats.rounds[input.size()-1]++;
            prev=s.prev;
            target=s.forward(input,input.size()>1);
            next.clear();
            return unsigned(input.size());
        };
        auto project_head=[&](bool greedy){
            auto& projection=native::Head::get(weights);
            auto ids=projection.run(weights,*target,greedy);
            if(greedy) next.assign(ids,ids+input.size());
            else scores=projection.logits;
        };
        auto project_adapter=[&](bool greedy){
            auto logits=s.predict(*target,weights.root);
            if(greedy){
                auto ids=native::top_tokens(logits);
                gbr::eval(ids);
                next.assign(ids.data<uint32_t>(),ids.data<uint32_t>()+input.size());
            }else scores=logits;
        };
        auto confirm_window=[&]{
            unsigned keep=options.generation_window(input,scores,next);
            next.resize(keep);
            return keep;
        };
        auto settle_rows=[&](int keep){return s.settle(input,keep,prev);};
        auto record_lookup=[&](int proposed,int accepted){
            stats.lookup_drafted+=proposed;
            stats.lookup_accepted+=accepted;
        };
        auto observe_rows=[&](int drafted){head.observe(next,drafted,!weights.adapters.empty());};
        auto record_acceptance=[&](int drafted,int accepted){
            stats.drafted+=drafted;
            stats.accepted+=accepted;
        };
        auto external_active=[&]{return bool(flash);};
        auto commit_external=[&](int keep){flash->commit(s.flash_layers,keep);};
        auto finish_round=[&](int drafted,int keep,int proposed){
            double elapsed=seconds(cycle);
            stats.draft_s+=draft_time;
            stats.verify_s+=elapsed-draft_time;
            if(use_cost) budget.record(drafted,keep-1,elapsed,proposed!=0);
            else if(!proposed) policy.record(drafted,keep-1,elapsed);
            hidden=rows(*target,0,keep);
        };
        auto deliver_row=[&](unsigned row){
            current=next[row];
            return send_token(current);
        };
        auto decode_round=[&](unsigned left,unsigned depth){
            bool cost=use_cost,adaptive=options.adaptive,adapted=!weights.adapters.empty(),greedy=options.greedy();
#include "rattle/decode_round.inc"
        };
        if(!decode_round(options.limit-stats.generated,depth)) break;
    }
    stats.total=seconds(start);
    return stats;
}
