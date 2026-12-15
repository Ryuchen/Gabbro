#pragma once
#include "proposals.h"
#include "prefix.h"
#include "inkling_draft.h"
#include <random>
#include <numeric>

struct Cancelled {};

struct Sampling {
    function<void()> poll;
    double temperature=0,top_p=1,min_p=0,presence=0,frequency=0,repetition=1;
    unordered_map<int,int> counts;
    unordered_map<int,double> bias;
    bool adjusted() const {return presence || frequency || repetition!=1 || !bias.empty();}

    function<int(const float*,int)> constrain;
    function<void(const float*,int,int)> report;
    bool adaptive=true,store_prefix=true,cost_aware=false;
    int top_k=0,depth=3,limit=128,chunk=1024;
    mt19937 rng{random_device{}()};
    int sample(const A& logits){
        if(!temperature && !adjusted() && !constrain && !report) return mx::argmax(logits).item<int>();
        auto x=mx::contiguous(mx::reshape(fp32(logits),{-1}));
        mx::eval(x);
        const auto* ptr=x.data<float>();
        vector<float> adjusted_scores;
        if(adjusted()){
            adjusted_scores.assign(ptr,ptr+x.size());
            for(auto [token,weight]:bias) adjusted_scores.at(token)+=weight;
            for(auto [token,count]:counts){
                auto& value=adjusted_scores.at(token);
                value=value<0?value*repetition:value/repetition;
                value-=presence+count*frequency;
            }
            ptr=adjusted_scores.data();
        }
        auto finish=[&](int id){
            if(report) report(ptr,int(x.size()),id);
            return id;
        };
        if(constrain) return finish(constrain(ptr,int(x.size())));
        if(!temperature) return finish(int(max_element(ptr,ptr+x.size())-ptr));

        vector<int> idx(x.size());
        iota(idx.begin(),idx.end(),0);
        int k=top_k?top_k:int(x.size());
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
    int cached=0,hot_hits=0,overlaps=0;

    int captures=0,replays=0,fused=0;
    int generated=0,drafted=0,accepted=0;
    int lookup_drafted=0,lookup_accepted=0,radix_rows=0;
    double ttft=0,total=0;
    int rounds[4]={};
    double draft_s=0,verify_s=0;
    string timing_fields() const {
        return "\"drafted\":"+to_string(drafted)+",\"accepted\":"+to_string(accepted)+
            ",\"draft_wall_ms\":"+to_string(draft_s*1000)+",\"verify_wall_ms\":"+to_string(verify_s*1000)+
            ",\"depth_counts\":["+to_string(rounds[0])+","+to_string(rounds[1])+","+
            to_string(rounds[2])+","+to_string(rounds[3])+"]";
    }
    bool stopped=false;
};

template<class Emit>
Stats generate(const Weights& weights,const vector<int>& prompt,Sampling options,Emit emit,const Vision* vision=nullptr,Prefix* prefix=nullptr,DraftProjection* accelerator=nullptr){
    if(weights.inkling){
        int depth=options.temperature || options.adjusted() || options.constrain || options.report?0:options.depth;
        if(!weights.arrays.contains("draft.mask_embed")) depth=0;
        InklingSession session(weights);
        InklingDraft draft(weights);
        Stats stats;
        auto start=Clock::now();
        optional<A> tail;
        vector<A> taps;
        int chunk=min(options.chunk,128);
        for(int i=0;i<int(prompt.size());i+=chunk){
            if(options.poll) options.poll();
            int end=min(i+chunk,int(prompt.size()));
            MemoryBudget::current().check("Prefill");
            auto h=session.forward({prompt.begin()+i,prompt.begin()+end},vision,depth?&taps:nullptr);
            tail=rows(h,end-i-1,end-i);
            if(depth) draft.commit(taps);
        }
        auto send=[&](int id){
            if(!stats.generated) stats.ttft=seconds(start);
            stats.generated++;
            if(id==weights.end_id || id==weights.stop_id || !emit(id)){
                stats.stopped=true;return false;
            }
            if(options.adjusted()) options.counts[id]++;
            return stats.generated<options.limit;
        };
        int id=options.sample(session.logits(*tail));
        while(send(id)){
            MemoryBudget::current().check("Decode");
            if(options.poll) options.poll();
            int n=min(depth,options.limit-stats.generated-1);
            if(!n){
                id=options.sample(session.logits(session.forward({id})));
                continue;
            }
            auto t=Clock::now();
            auto block=draft.propose(id,n);
            stats.draft_s+=seconds(t);
            stats.drafted+=n;stats.rounds[n]++;
            block.insert(block.begin(),id);
            t=Clock::now();
            auto trial=session;
            auto hidden=trial.forward(block,nullptr,&taps);
            auto predictions=mx::argmax(session.logits(hidden),1);
            mx::eval(predictions);
            int accepted=0;
            while(accepted<n && predictions.data<uint32_t>()[accepted]==uint32_t(block[accepted+1]))
                accepted++;
            id=int(predictions.data<uint32_t>()[accepted]);
            stats.accepted+=accepted;
            bool done=false;
            for(int j=1;j<=accepted;j++){
                if(!send(block[j])){done=true;break;}
            }
            if(done) break;
            if(accepted==n){
                swap(session.cache,trial.cache);
                session.offset=trial.offset;
            }else{
                block.resize(accepted+1);
                session.forward(block,nullptr,&taps);
            }
            draft.commit(taps);
            stats.verify_s+=seconds(t);
        }
        stats.total=seconds(start);
        return stats;
    }
    if(weights.dense){
        if(vision) throw invalid_argument("Text-only model");
        DenseSession dense(weights);
        Stats stats;
        auto start=Clock::now();
        optional<A> tail;
        if(prefix){
            if(auto hit=prefix->lookup(prompt,false)){
                stats.cached=dense.offset=int(hit->tokens.size());
                dense.layers=hit->layers;
                tail=hit->hidden;
            }
        }
        for(int i=dense.offset;i<int(prompt.size());i+=options.chunk){
            if(options.poll) options.poll();
            int end=min(i+options.chunk,int(prompt.size()));
            MemoryBudget::current().check("Prefill");
            tail=dense.forward({prompt.begin()+i,prompt.begin()+end});
            if(prefix && options.store_prefix && Prefix::checkpoint(end,int(prompt.size()),options.chunk)){
                Prefix::Snapshot item;
                item.tokens.assign(prompt.begin(),prompt.begin()+end);
                item.hidden=tail;
                item.layers=dense.layers;
                prefix->store(std::move(item));
            }
        }
        for(int i=0;i<options.limit;i++){
            MemoryBudget::current().check("Decode");
            if(options.poll) options.poll();
            auto logits=weights.linear(weights.head,*tail);
            int id=options.sample(logits);
            if(i==0) stats.ttft=seconds(start);
            stats.generated++;
            if(id==weights.end_id || id==weights.stop_id || id==151645 || !emit(id)){
                stats.stopped=true;break;
            }
            if(options.adjusted()) options.counts[id]++;
            if(i+1<options.limit) tail=dense.forward({id});
        }
        stats.total=seconds(start);
        return stats;
    }
    Session s(weights);
    s.accelerator=accelerator;
    s.prompt_length=int(prompt.size());
    s.vision=vision;
    Stats stats;
    DraftHead head(prompt);
    PromptLookup lookup(prompt);
    auto start=Clock::now();
    auto send_token=[&](int id){
        stats.captures=s.captures;stats.replays=s.replays;stats.fused=s.fused;
        stats.radix_rows=s.radix_rows;
        stats.hot_hits=s.hot_hits;stats.overlaps=s.overlaps;
        if(options.adjusted()) options.counts[id]++;
        stats.generated++;
        if(stats.generated==1) stats.ttft=seconds(start);
        lookup.append(id);
        stats.stopped=id==248046 || id==248044 || !emit(id);
        return !stats.stopped && stats.generated<options.limit;
    };
    int size=int(prompt.size()),depth=(options.temperature || options.adjusted() || options.constrain)?0:options.depth;
    bool use_cost=options.cost_aware && options.adaptive && depth;
    s.shared_expert=use_cost && accelerator && ane::ane_fw_events_available();
    int current=-1;
    optional<A> hidden;
    vector<int> next;
    if(prefix && !vision) hidden=prefix->restore(s,prompt,depth>0);
    if(hidden){
        stats.cached=s.offset;
        if(size==s.offset){
            int n=hidden->shape(0);
            current=options.sample(s.predict(rows(*hidden,n-1,n),weights.root));
            if(!send_token(current)){stats.total=seconds(start);return stats;}
        }
        if(depth){
            next.assign(prompt.begin()+s.draft_offset+1,prompt.begin()+min(size,s.offset+1));
            if(size==s.offset) next.push_back(current);
            else{
                mx::eval(s.draft(next,*hidden,s.draft_cache,s.draft_offset));
                s.draft_offset=s.offset;
            }
        }
    }
    for(int i=s.offset;i<size;i+=options.chunk){

        if(options.poll) options.poll();
        int end=min(i+options.chunk,size),n=end-i;
        MemoryBudget::current().check("Prefill");
        hidden=s.forward({prompt.begin()+i,prompt.begin()+end});
        mx::eval(*hidden);
        if(prefix && options.store_prefix && !vision && Prefix::checkpoint(end,size,options.chunk)) prefix->save(s,prompt,*hidden,depth>0);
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
    CompletionPolicy budget(depth,size);
    vector<int> delayed;
    vector<A> states;
    while(stats.generated<options.limit){
        MemoryBudget::current().check("Decode");
        if(options.poll) options.poll();
        auto cycle=Clock::now();
        int count=use_cost?budget.choose(options.limit-stats.generated):min(options.adaptive?policy.choose():depth,options.limit-stats.generated-1);

        vector<int> input{current};
        int proposed=depth && !vision?lookup.propose(input,min(depth,options.limit-stats.generated-1)):0;
        bool defer=use_cost && !count;
        if(defer){
            delayed.insert(delayed.end(),next.begin(),next.end());states.push_back(*hidden);
        }else if(!states.empty()){
            delayed.insert(delayed.end(),next.begin(),next.end());next.swap(delayed);delayed.clear();
            states.push_back(*hidden);hidden=mx::concatenate(states,0);states.clear();
            if(hidden->shape(0)!=int(next.size()) || s.draft_offset+int(next.size())!=s.offset)throw runtime_error("draft alignment");
        }
        if(depth && !defer){
            // Only confirmed target states enter the persistent draft cache.
            auto d=s.draft(next,*hidden,s.draft_cache,s.draft_offset);
            s.draft_offset+=int(next.size());
            if(proposed){
                mx::async_eval({d});
                count=0;
            }
            Cache tentative=s.draft_cache;
            for(int j=0;j<count;j++){
                auto tail=rows(d,d.shape(0)-1,d.shape(0));
                int guess=head.predict(s,tail);
                input.push_back(guess);
                if(guess==248046 || guess==248044) break;
                if(j+1<count) d=s.draft({guess},tail,tentative,s.draft_offset+j);
            }
        }
        double draft_time=seconds(cycle);
        stats.rounds[input.size()-1]++;
        int prev=s.prev,older=s.older;
        auto target=s.forward(input,input.size()>1);
        auto logits=s.predict(target,weights.root);
        next.clear();
        if(input.size()==1) next.push_back(options.sample(logits));
        else{
            auto ids=mx::argmax(logits,1);
            mx::eval(ids);
            auto predictions=ids.data<uint32_t>();
            optional<A> scores;
            if(options.report){
                scores=mx::contiguous(fp32(logits));
                mx::eval(*scores);
            }
            for(size_t j=0;j<input.size();j++){
                next.push_back(int(predictions[j]));
                if(scores && stats.generated+int(j)<options.limit)
                    options.report(scores->data<float>()+j*logits.shape(-1),logits.shape(-1),next.back());
                if(j+1==input.size() || next.back()!=input[j+1]) break;
            }
            if(proposed){
                stats.lookup_drafted+=proposed;
                stats.lookup_accepted+=int(next.size())-1;
            }else head.observe(next,int(input.size())-1);
            stats.drafted+=input.size()-1;
            stats.accepted+=next.size()-1;
            s.settle(input,int(next.size()),prev,older);
        }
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
