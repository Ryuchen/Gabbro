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
        auto x=native::token_scores(logits);
        return sample(x.data(),int(x.size()));
    }
    int sample(const float* ptr,int width){
        vector<float> adjusted_scores;
        if(adjusted()){
            adjusted_scores.assign(ptr,ptr+width);
            for(auto [token,weight]:bias) adjusted_scores.at(token)+=weight;
            for(auto [token,count]:counts){
                auto& value=adjusted_scores.at(token);
                value=value<0?value*repetition:value/repetition;
                value-=presence+count*frequency;
            }
            ptr=adjusted_scores.data();
        }
        auto finish=[&](int id){
            if(report) report(ptr,width,id);
            return id;
        };
        if(thinking_budget==0) return finish(248069);
        if(constrain) return finish(constrain(ptr,width));
        if(!temperature) return finish(int(max_element(ptr,ptr+width)-ptr));

        vector<int> idx(width);
        iota(idx.begin(),idx.end(),0);
        int k=top_k?top_k:width;
        partial_sort(idx.begin(),idx.begin()+k,idx.end(),[&](int a,int b){return ptr[a]>ptr[b];});
        vector<double> prob(k);
        for(int i=0;i<k;i++) prob[i]=exp((ptr[idx[i]]-ptr[idx[0]])/temperature);
        if(min_p>0) while(k>1 && prob[k-1]<min_p) k--;
        prob.resize(k);
        double cutoff=accumulate(prob.begin(),prob.end(),0.)*top_p;
        int n=0;
        do{cutoff-=prob[n++];}while(n<k && cutoff>0);
        return finish(idx[discrete_distribution<int>(prob.begin(),prob.begin()+n)(rng)]);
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
    auto confirm=[&](int id){
        if(id==248069) options.thinking_budget=-1;
        else if(options.thinking_budget>0) options.thinking_budget--;
        if(options.adjusted()) options.counts[id]++;
        return id;
    };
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
    if(hidden){
        stats.cached=s.offset;
        rattle::Range range;
        bool exact=rattle::resume(size,s.offset,s.draft_offset,range);
        if(exact){
            int n=hidden->shape(0);
            current=confirm(options.thinking_budget==0 && !options.report?248069:options.sample(s.predict(rows(*hidden,n-1,n),weights.root)));
            if(!send_token(current)){stats.total=seconds(start);return stats;}
        }
        if(depth && !flash){
            next.assign(prompt.begin()+range.begin,prompt.begin()+range.end);
            if(exact) next.push_back(current);
            else{
                gbr::eval(s.draft(next,*hidden,s.draft_cache,s.draft_offset));
                s.draft_offset=s.offset;
            }
        }
    }
    // Match the single-row projection used for the final prompt token.
    for(int i=s.offset;i<size;){

        if(options.poll) options.poll();
        int end=i==size-1?size:min(i+options.chunk,size-1),n=end-i;
        MemoryBudget::current().check("Prefill");
        hidden=s.forward({prompt.begin()+i,prompt.begin()+end});
        gbr::eval(*hidden);
        if(flash) flash->commit(s.flash_layers,n);
        if(prefix && options.store_prefix && !vision && rattle::checkpoint(end,size,options.chunk)) prefix->save(s,prompt,*hidden,depth>0);
        if(end==size){
            current=confirm(options.thinking_budget==0 && !options.report?248069:options.sample(s.predict(rows(*hidden,n-1,n),weights.root)));
            if(!send_token(current)){stats.total=seconds(start);return stats;}
        }
        if(depth && !flash){
            rattle::Range range;
            bool exact=rattle::resume(size,end,i,range);
            next.assign(prompt.begin()+range.begin,prompt.begin()+range.end);
            if(exact) next.push_back(current);
            else{
                auto d=s.draft(next,*hidden,s.draft_cache,s.draft_offset);
                gbr::eval(d);
                s.draft_offset+=n;
            }
        }
        i=end;
    }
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
        int count=use_cost?budget.choose(options.limit-stats.generated):min(options.adaptive?policy.choose():depth,options.limit-stats.generated-1);

        int available=native::verification_depth(s.offset,min(depth,options.limit-stats.generated-1));
        count=min(count,available);
        if(flash && use_cost && budget.pause){
            s.capture_flash=false;
            flash.reset();
            depth=0;
            use_cost=false;
            policy=DepthPolicy(0);
        }
        vector<int> input{current};
        int proposed=!flash && depth && !vision && (!use_cost || count)?lookup.propose(input,use_cost?count:available):0;
        if(flash && count) flash->propose(weights,input,count);
        bool defer=!flash && use_cost && !count;
        if(defer){
            delayed.insert(delayed.end(),next.begin(),next.end());states.push_back(*hidden);
        }else if(!states.empty()){
            delayed.insert(delayed.end(),next.begin(),next.end());next.swap(delayed);delayed.clear();
            if(s.draft_offset+int(next.size())!=s.offset)throw runtime_error("draft alignment");
        }
        if(!flash && depth && !defer){
            // draft_offset bounds the confirmed prefix. Speculative rows beyond
            // it are overwritten before attention or QSA can read them again.
            auto d=s.draft(next,*hidden,s.draft_cache,s.draft_offset,states);
            states.clear();
            s.draft_offset+=int(next.size());
            if(proposed){
                gbr::async_eval({d});
                count=0;
            }
            for(int j=0;j<count;j++){
                auto tail=rows(d,d.shape(0)-1,d.shape(0));
                int guess=head.predict(s,tail);
                input.push_back(guess);
                if(guess==248046 || guess==248044) break;
                if(j+1<count) d=s.draft({guess},tail,s.draft_cache,s.draft_offset+j);
            }
        }
        double draft_time=seconds(cycle);
        stats.rounds[input.size()-1]++;
        int prev=s.prev;
        auto target=s.forward(input,input.size()>1);
        next.clear();
        vector<float> scores;
        if(weights.adapters.empty()){
            auto& projection=native::Head::get(weights);
            auto ids=projection.run(weights,target);
            if(!options.greedy()) scores=native::token_scores(*projection.logits);
            else next.assign(ids,ids+input.size());
        }else{
            auto logits=s.predict(target,weights.root);
            if(options.greedy()){
                auto ids=native::top_tokens(logits);
                gbr::eval(ids);
                next.assign(ids.data<uint32_t>(),ids.data<uint32_t>()+input.size());
            }else scores=native::token_scores(logits);
        }
        // A deterministic proposal has unit mass on one ID. A target draw
        // conditioned on disagreement is exactly the rejection residual.
        int width=int(scores.size()/input.size());
        for(size_t j=0;j<input.size();j++){
            bool close=options.thinking_budget==0;
            if(width) next.push_back(options.sample(scores.data()+j*width,width));
            if(close) next[j]=248069;
            confirm(next[j]);
            if(!rattle::verify(input.size(),j+1,next[j],input.data())){
                next.resize(j+1);
                break;
            }
        }
        if(input.size()>1){
            int accepted=s.settle(input,int(next.size()),prev);
            if(proposed){
                stats.lookup_drafted+=proposed;
                stats.lookup_accepted+=accepted;
            }else head.observe(next,int(input.size())-1);
            stats.drafted+=input.size()-1;
            stats.accepted+=accepted;
        }
        if(flash) flash->commit(s.flash_layers,int(next.size()));
        double elapsed=seconds(cycle);
        stats.draft_s+=draft_time;
        stats.verify_s+=elapsed-draft_time;
        if(use_cost) budget.record(int(input.size())-1,int(next.size())-1,elapsed,proposed!=0);
        else if(!proposed) policy.record(int(input.size())-1,int(next.size())-1,elapsed);
        hidden=rows(target,0,int(next.size()));
        for(int id:next){
            current=id;
            if(!send_token(id)){stats.total=seconds(start);return stats;}
        }
    }
    stats.total=seconds(start);
    return stats;
}
