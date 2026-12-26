#pragma once
#include "proposals.h"
#include "dflash.h"
#include "prefix.h"
#include "metal_head.h"
#include <random>
#include <cstdint>

struct Cancelled {};

struct SamplingStream {
    using result_type=uint32_t;
    array<result_type,rattle::model::random_words> words;
    unsigned index;
    static constexpr result_type min(){return 0;}
    static constexpr result_type max(){return UINT32_MAX;}
    bool operator==(const SamplingStream&) const = default;
    explicit SamplingStream(result_type value){seed(value);}
    void seed(result_type seed){
        index=0;
        auto count=words.size();
        auto put_word=[&](unsigned i,unsigned word){words[i]=word;};
#include "rattle/random_seed.inc"
    }
    result_type operator()(){
        auto count=words.size();
        auto word_at=[&](unsigned i){return words[i];};
        auto replace_word=[&](unsigned i,unsigned word){words[i]=word;};
        auto advance_index=[&](unsigned i){index=i;};
#include "rattle/random_word.inc"
    }
};

struct Stats;

struct Proposal {
    int token=0;
    vector<double> mass;
};

struct Sampling {
    Stats* live=nullptr;
    string mtp_sampling="target";
    function<void()> poll;
    double burst_seconds=0;
    static double burst_limit(const string& mode){
        auto modes=size(rattle::model::burst_modes);
        auto matches=[&](unsigned i){return mode==rattle::model::burst_modes[i];};
        double seconds=0;
        auto set_duration=[&](double value){seconds=value;};
        auto invalid_mode=[]{throw invalid_argument("Invalid burst_decode_mode");};
#include "rattle/burst_duration.inc"
        return seconds;
    }
    string burst=rattle::model::burst_modes[0];
    double warm_interval=0;
    int warm_window=rattle::model::warm_window;
    int thinking_default=-1,thinking_budget=-1;
    filesystem::path draft_directory;
    bool dflash=false,dmtp=false;
    const FlashWeights* flash_weights=nullptr;
    string strategy=rattle::model::default_strategy;
    double temperature=0,top_p=1,min_p=0,presence=0,frequency=0,repetition=1;
    unordered_map<int,int> counts;
    unordered_map<int,double> bias;
    unsigned sample_mode() const {
        return rattle::rattle_sample_mode(presence!=0,frequency!=0,repetition!=1,!bias.empty(),
                                          temperature!=0,bool(constrain),bool(report));
    }

    function<int(const float*,int)> constrain;
    function<void(const float*,int,int)> report;
    bool packed_kv=false;
    bool adaptive=true,store_prefix=true,cost_aware=false;
    int top_k=0,depth=rattle::model::default_depth,limit=rattle::model::default_limit,chunk=rattle::model::default_chunk;
    SamplingStream rng{random_device{}()};
    static unsigned rank_tokens(const float* scores,unsigned width,unsigned k,vector<int>& ids,
                                const function<bool(int)>& viable={}){
        bool constrained=bool(viable);
        auto invalid_count=[]{throw invalid_argument("Invalid candidate count");};
        auto resize_candidates=[&](unsigned count){ids.resize(count);};
        auto read_id=[&](unsigned i){return ids[i];};
        auto save_id=[&](unsigned i,int id){ids[i]=id;};
        auto precedes=[&](unsigned a,unsigned b){
            auto score=[&](unsigned id){return scores[id];};
#include "rattle/candidate_order.inc"
        };
        auto adjust_heap=[&](unsigned start,unsigned count,bool climb,bool pop){
#include "rattle/heap_adjust.inc"
        };
#include "rattle/sample_rank.inc"
    }
    bool greedy() const {return sample_mode()==0;}
    int sample(const A& logits){
        auto mode=sample_mode();
        auto best_token=[&]{return native::top_tokens(logits).item<uint32_t>();};
        auto sample_values=[&]{
            auto values=native::token_scores(logits);
            return sample_scores(values);
        };
#include "rattle/sample_logits.inc"
    }
    int sample_scores(vector<float>& values,Proposal* draft=nullptr,const Proposal* proposal=nullptr){
        int width=int(values.size());
        auto ptr=values.data();
        auto adjust_scores=[&]{
            auto b=bias.begin();
            auto c=counts.begin();
            size_t biases=bias.size(),penalties=counts.size();
            int token=0;
            double amount=0;
            auto next_bias=[&]{token=b->first;amount=b->second;++b;};
            auto next_penalty=[&]{token=c->first;amount=c->second;++c;};
            auto weight=[&]{return amount;};
            auto score=[&]{return values.at(token);};
            auto store_score=[&](double v){values.at(token)=float(v);};
            auto repetition_scale=[&]{return repetition;};
            auto presence_cost=[&]{return presence;};
            auto frequency_cost=[&]{return frequency;};
#include "rattle/sample_adjust.inc"
        };
        auto report_token=[&](int id){
            if(report) report(ptr,width,id);
            return id;
        };
        bool close=thinking_budget==0,constrained=bool(constrain),deterministic=!temperature,trim=min_p>0;
        unsigned top_k=this->top_k;
        auto constrained_token=[&]{return constrain(ptr,width);};
        auto maximum=[&]{
            auto logit=[&](unsigned i){return ptr[i];};
#include "rattle/sample_maximum.inc"
        };
        vector<int> idx;
        vector<double> prob;
        auto rank_candidates=[&](unsigned k){rank_tokens(ptr,width,k,idx);};
        auto target_mass=[&](unsigned count,unsigned trim){
            prob.resize(count);
            auto ranked_score=[&](unsigned i){return ptr[idx[i]];};
            auto round_score=[](double value){return float(value);};
            auto temperature_scale=[&]{return temperature;};
            auto exponential=[](double x){return exp(x);};
            auto probability=[&](unsigned i){return prob[i];};
            auto store_probability=[&](unsigned i,double v){prob[i]=v;};
            auto minimum_mass=[&]{return min_p;};
            auto nucleus=[&]{return top_p;};
#include "rattle/sample_mass.inc"
        };
        auto next_word=[&]{return rng();};
        auto cumulative=[&](unsigned i){return prob[i];};
        auto candidate=[&](unsigned i){return idx[i];};
        auto sample_mass=[&](unsigned count,unsigned trim){
            unsigned n=target_mass(count,trim);
            if(!draft && !proposal) return n;
            prob[n-1]=1;
            if(draft){
                draft->mass.resize(width);
                for(unsigned i=0;i<n;i++) draft->mass[idx[i]]=prob[i]-(i?prob[i-1]:0);
                return n;
            }
            unsigned proposed=proposal->token;
            auto proposal_probability=[&](unsigned id){return proposal->mass[id];};
            auto store_mass=[&](unsigned i,double value){prob[i]=value;};
            auto accept_proposal=[&]{idx[0]=proposed;};
#include "rattle/rejection_mass.inc"
        };
#include "rattle/sample_token.inc"
    }
    int confirm(int id){
        bool limited=thinking_budget>0,adjusted=sample_mode()==2;
        auto clear_budget=[&]{thinking_budget=-1;};
        auto consume_budget=[&]{thinking_budget--;};
        auto count_token=[&](int token){counts[token]++;};
#include "rattle/confirm_token.inc"
    }
    unsigned generation_window(const vector<int>& input,const optional<A>& logits,vector<int>& next,const vector<Proposal>& proposals={}){
        unsigned rows=input.size();
        bool scores=bool(logits);
        vector<float> values;
        auto evaluate_scores=[&]{gbr::eval(*logits);};
        auto exhausted=[&]{return thinking_budget==0;};
        auto score_count=[&]{return logits->size();};
        auto sample_row=[&](size_t first,size_t width){
            auto begin=logits->data<__fp16>()+first;
            values.assign(begin,begin+width);
            auto proposal=next.size()<proposals.size()?&proposals[next.size()]:nullptr;
            next.push_back(sample_scores(values,nullptr,proposal));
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
    int rounds[8]={};
    int flash_width=0,flash_segments=0,dmtp_rounds=0,mtp_rounds=0;
    bool dmtp=false;
    bool wide=false,rejection=false;
    int mtp_trials[7]={},mtp_hits[7]={};
    int gpu_windows=0,coarse_drafts=0,history_drafted=0;
    double draft_s=0,verify_s=0;
    string timing_fields() const {
        auto depths=[](const int* counts,int size){
            string result="[";
            for(int i=0;i<size;i++) result+=(i?",":"")+to_string(counts[i]);
            return result+"]";
        };
        return string("\"mtp_rejection_active\":")+(rejection?"true":"false")+",\"dmtp_active\":"+(dmtp?"true":"false")+",\"dmtp_rounds\":"+to_string(dmtp_rounds)+
            ",\"mtp_rounds\":"+to_string(mtp_rounds)+",\"dflash_width\":"+to_string(flash_width)+",\"dflash_segments\":"+to_string(flash_segments)+","+string("\"dflash_active\":")+(external_draft && !dmtp?"true,":"false,")+"\"drafted\":"+to_string(drafted)+",\"accepted\":"+to_string(accepted)+
            ",\"decode_tokens\":"+to_string(max(0,generated-1))+
            ",\"mtp_trials\":"+depths(mtp_trials,wide?7:3)+",\"mtp_hits\":"+depths(mtp_hits,wide?7:3)+
            ",\"gpu_windows\":"+to_string(gpu_windows)+",\"coarse_drafts\":"+to_string(coarse_drafts)+
            ",\"history_drafted\":"+to_string(history_drafted)+
            ",\"draft_wall_ms\":"+to_string(draft_s*1000)+",\"verify_wall_ms\":"+to_string(verify_s*1000)+
            ",\"depth_counts\":"+depths(rounds,external_draft || wide?8:4);
    }
    bool stopped=false;
};

inline void seed_prompt(Session& s,const vector<int>& prompt,const A& hidden,unsigned position,int current,vector<int>& next){
    rattle::Range range;
    bool exact=rattle::resume(prompt.size(),position,s.draft_offset,range);
    auto [begin,end]=range;
    auto stage_tokens=[&](unsigned first,unsigned last){next.assign(prompt.begin()+first,prompt.begin()+last);};
    auto append_current=[&]{next.push_back(current);};
    auto advance_draft=[&](int last){
        gbr::async_eval({s.draft(next,hidden,s.draft_cache,s.draft_offset)});
        s.draft_offset=last;
    };
#include "rattle/draft_seed.inc"
}

struct PackedPrompt {
    const vector<int>& ids;
    const Sampling& options;
    Prefix* prefix;
    unique_ptr<Session> state;
    optional<A> hidden;
    int requests=0,tokens=0;
    double elapsed=0;

    bool speculative() const {return options.depth && !options.constrain;}
    bool cold() const {
        return !prefix || (!prefix->probe(ids,speculative()) && !prefix->disk_probe(ids,speculative()));
    }
    static void run(const Weights& weights,vector<PackedPrompt*> group,const function<void()>& poll){
        auto start=Clock::now();
        for(auto* row:group){
            row->requests=int(group.size());
            row->state=make_unique<Session>(weights);
            row->state->prompt_length=int(row->ids.size());
            row->state->packed_kv=row->options.packed_kv;
        }
        while(group.size()>1){
            poll();
            MemoryBudget::current().check("Packed prefill");
            auto width=[](auto* row){return min(row->options.chunk,row->state->prompt_length-1-row->state->offset);};
            stable_sort(group.begin(),group.end(),[&](auto* a,auto* b){return width(a)>width(b);});
            Session batch(weights);
            vector<int> input;
            for(auto* row:group){
                auto& s=*row->state;
                if(row->hidden && row->speculative()){
                    vector<int> next;
                    seed_prompt(s,row->ids,*row->hidden,s.offset,-1,next);
                }
                int end=s.offset+width(row);
                int begin=int(input.size());
                input.insert(input.end(),row->ids.begin()+s.offset,row->ids.begin()+end);
                batch.segments.push_back({s,begin,int(input.size())});
            }
            batch.prompt_length=int(input.size());
            auto hidden=batch.forward(input);
            gbr::eval(hidden);
            for(size_t i=0;i<group.size();++i){
                auto* row=group[i];
                auto [s,begin,end]=batch.segments[i];
                s.offset+=end-begin;
                row->tokens=s.offset;
                row->hidden=rows(hidden,begin,end);
                if(row->prefix && row->options.store_prefix &&
                   rattle::rattle_checkpoint(s.offset,s.prompt_length,row->options.chunk))
                    row->prefix->save(s,row->ids,*row->hidden,row->speculative());
                row->elapsed=seconds(start);
            }
            erase_if(group,[](auto* row){return row->tokens+1>=int(row->ids.size());});
        }
    }
};

template<class Emit>
Stats generate(const Weights& weights,const vector<int>& prompt,Sampling options,Emit emit,const Vision* vision=nullptr,Prefix* prefix=nullptr,DraftProjection* accelerator=nullptr,PackedPrompt* packed_prompt=nullptr){
    Session local_session(weights);
    Session& s=packed_prompt?*packed_prompt->state:local_session;
    s.packed_kv=options.packed_kv;
    optional<FlashDraft> flash;
    const bool dmtp=options.dmtp;
    if(dmtp && (vision || !weights.adapters.empty())) throw invalid_argument("DMTP requires the unadapted text model");
    if(options.flash_weights){
        if(options.depth<1 || options.depth>7) throw invalid_argument("DFlash2 requires 1 to 7 proposals");
        flash.emplace(*options.flash_weights,dmtp?nullptr:accelerator);
        s.prepare_flash=[&](const vector<A>& layers){flash->prepare(layers);};
        s.capture_flash=true;
        s.capture_dmtp=dmtp;
        accelerator=nullptr;
    }
    s.wide_verification=dmtp || (!flash && options.depth>3);
    s.accelerator=accelerator;
    s.prompt_length=int(prompt.size());
    s.vision=vision;
    Stats local;
    auto& stats=options.live?*options.live:local;
    stats.external_draft=flash.has_value();
    stats.dmtp=dmtp;
    DraftHead head(prompt);
    PromptLookup lookup(prompt);
    auto start=Clock::now();
    if(packed_prompt) start-=chrono::duration_cast<Clock::duration>(chrono::duration<double>(packed_prompt->elapsed));
    auto send_token=[&](int id){
        stats.captures=s.captures;stats.replays=s.replays;stats.fused=s.fused;
        stats.radix_rows=s.radix_rows;
        stats.coarse_drafts=head.coarse;
        stats.hot_hits=s.hot_hits;stats.overlaps=s.overlaps;

        stats.generated++;
        if(stats.generated==1) stats.ttft=seconds(start);
        lookup.append(id);
        auto action=rattle::delivery(id,stats.generated,options.limit,emit);
        stats.stopped=action==0;
        return action==2;
    };
    int size=int(prompt.size()),current=-1;
    optional<A> hidden;
    if(packed_prompt) hidden=std::move(packed_prompt->hidden);
    vector<int> next;
    bool use_cost=false,mtp=false,store=false,external=bool(flash);
    auto setup=[&](int requested,bool adaptive,bool cost_aware){
        bool constrained=bool(options.constrain),packed=s.packed_kv,multimodal=vision!=nullptr,accelerated=accelerator!=nullptr;
        auto shared_events=[]{return ane::ane_fw_events_available();};
        auto set_policy=[&](bool cost,bool shared,bool draft){
            use_cost=cost && !dmtp;
            s.shared_expert=shared;
            mtp=draft || dmtp;
        };
        auto use_prefix=[&](bool speculative){
            if(!prefix) return;
            if(!packed_prompt) hidden=prefix->restore(s,prompt,speculative);
            store=options.store_prefix;
        };
#include "rattle/generation_setup.inc"
    };
    int depth=setup(options.depth,options.adaptive,options.cost_aware);
    stats.wide=!flash && depth>3;
    stats.rejection=mtp && !flash && options.temperature>0 && options.mtp_sampling=="rejection";
    stats.cached=packed_prompt?0:s.offset;
    auto prefill=[&](unsigned size,unsigned chunk,unsigned cached){
        vector<int> staging;
        future<Weights::Packed> pending;
        auto forward_prompt=[&](unsigned begin,unsigned end,unsigned next_end){
            if(options.poll) options.poll();
            MemoryBudget::current().check("Prefill");
            if(!pending.valid()) staging.assign(prompt.begin()+begin,prompt.begin()+end);
            hidden=s.forward(staging,false,std::move(pending));
            if(next_end>end){
                staging.assign(prompt.begin()+end,prompt.begin()+next_end);
                Session::validate_ids(staging,"Invalid embedding ID");
                pending=s.prefetch_ple(staging);
            }
            gbr::eval(*hidden);
        };
        auto commit_prompt=[&](int n){flash->commit(s.flash_layers,n,true);};
        auto save_prompt=[&]{prefix->save(s,prompt,*hidden,mtp);};
        auto first_token=[&]{
            int height=hidden->shape(0);
            bool exhausted=options.thinking_budget==0,reporting=bool(options.report);
            auto sample_last=[&](int begin,int end){
                return options.sample(s.predict(rows(*hidden,begin,end),weights.root));
            };
            auto confirm_first=[&](int id){
                current=options.confirm(id);
                return send_token(current);
            };
#include "rattle/prompt_token.inc"
        };
        auto seed_draft=[&](unsigned position){
            seed_prompt(s,prompt,*hidden,position,current,next);
        };
#include "rattle/prefill.inc"
    };
    if(!prefill(size,options.chunk,s.offset)){
        if(flash) flash->finish();
        stats.total=seconds(start);
        return stats;
    }
    // The buffer pool is shared across requests. Leave room for recycled decode
    // buffers after prefill and restore the caller's limit even on cancellation.
    struct DecodeCache {
        size_t previous=gbr::set_cache_limit(rattle::rattle_decode_budget(MemoryBudget::current().remaining()));
        ~DecodeCache(){gbr::set_cache_limit(previous);}
    } cache;
    DepthPolicy policy(depth);
    CompletionPolicy budget(depth);
    unsigned context=0;
    vector<int> delayed;
    vector<A> states;
    auto burst_start=Clock::now();
    int limit=options.limit;
    bool polling=bool(options.poll);
    auto generated=[&]{return stats.generated;};
    auto check_decode=[]{MemoryBudget::current().check("Decode");};
    auto burst_elapsed=[&]{return seconds(burst_start);};
    auto burst_limit=[&]{return options.burst_seconds;};
    auto poll_request=[&]{
        options.poll();
        burst_start=Clock::now();
    };
    array<unsigned,2> micros{};
    auto next_round=[&](unsigned left){
        bool parallel=false;
        auto cycle=Clock::now();
        int capacity=depth;
        if(options.adaptive && !flash && depth){
            unsigned length=s.offset+1,parts=native::partitions(length);
            auto region=rattle::rattle_draft_context(length,parts);
            if(region!=context){
                context=region;
                budget=CompletionPolicy(depth);
                policy=DepthPolicy(depth);
            }
            capacity=rattle::rattle_draft_capacity(MemoryBudget::current().remaining(),parts,
                rattle::model::query_heads,rattle::model::vocabulary,stats.rejection,depth);
            budget.limit=policy.maximum=capacity;
        }
        auto cost_depth=[&](int left){return budget.choose(left);};
        auto adaptive_depth=[&]{return policy.choose();};
        auto available_depth=[&](int limit){return native::verification_depth(s.offset,min(limit,capacity));};
        vector<int> input{current};
        vector<Proposal> proposals;
        auto proposal_window=[&](unsigned requested,unsigned available,bool vision){
            bool cost=use_cost,external=bool(flash),paused=budget.pause!=0,pending=!states.empty();
            auto stop_flash=[&]{
                flash->finish();
                s.capture_flash=false;
                flash.reset();
                depth=0;
                use_cost=false;
                policy=DepthPolicy(0);
            };
            auto propose_flash=[&](int count){
                flash->propose(weights,head,input,count);
                stats.flash_width=head.distinct;
            };
            auto lookup_prompt=[&](int limit){return unsigned(lookup.propose(input,limit,stats.history_drafted));};
            auto defer_draft=[&]{
                delayed.insert(delayed.end(),next.begin(),next.end());
                states.push_back(*hidden);
            };
            auto merge_draft=[&]{
                delayed.insert(delayed.end(),next.begin(),next.end());
                next.swap(delayed);
                delayed.clear();
            };
            auto draft_start=[&]{return s.draft_offset;};
            auto pending_rows=[&]{return next.size();};
            auto accepted_end=[&]{return s.offset;};
            auto invalid_alignment=[]{throw runtime_error("draft alignment");};
            auto run_mtp=[&](unsigned count,unsigned proposed,int first,int end){
                // Speculative rows beyond draft_offset are overwritten before attention reads them.
                auto d=s.draft(next,*hidden,s.draft_cache,first,states);
                states.clear();
                s.draft_offset=end;
                auto publish_draft=[&]{gbr::async_eval({d});};
                vector<A> guesses;
                guesses.reserve(count);
                optional<Sampling> draft;
                if(stats.rejection && !proposed){
                    draft=options;
                    draft->report={};
                    proposals.reserve(count);
                }
                bool priced=!draft && rattle::rattle_draft_pricing(use_cost,budget.probing,count,budget.cost[count]!=0);
                optional<A> confidence,prediction;
                auto hidden_rows=[&]{return d.shape(0);};
                auto last_hidden=[&](int begin,int limit){d=rows(d,begin,limit);};
                auto chain_position=[&]{return s.draft_offset;};
                auto continue_draft=[&](unsigned offset){
                    d=s.draft_rows(guesses.back(),d,s.draft_cache,offset);
                };
                auto queue_draft=[&](unsigned,bool measure){
                    if(draft){
                        auto values=native::token_scores(s.predict(d,"mtp."));
                        auto& q=proposals.emplace_back();
                        q.token=draft->confirm(draft->sample_scores(values,&q));
                        guesses.push_back(A({q.token}));
                        return;
                    }
                    guesses.push_back(head.predict(s,d,measure?&confidence:nullptr,parallel?&prediction:nullptr));
                };
                auto confidence_value=[&]{
                    gbr::eval(vector<A>{guesses.back(),*confidence});
                    return confidence->item<float>();
                };
                auto extend_chain=[&](unsigned depth,double survival,double expected_tokens){
                    return budget.extend(depth,survival,expected_tokens);
                };
                auto evaluate_drafts=[&]{gbr::eval(guesses);};
                auto read_draft=[&](unsigned index){
                    int token=guesses.at(index).data<int>()[0];
                    input.push_back(token);
                    return token;
                };
#include "rattle/draft_chain.inc"
                if(draft) options.rng=draft->rng;
                if(parallel && input.back()!=248046 && input.back()!=248044){
                    flash->continue_mtp(weights,head,input,available,*prediction);
                    stats.flash_width=head.distinct;
                }
            };
            if(dmtp){
                parallel=rattle::rattle_dmtp_route(stats.dmtp_rounds+stats.mtp_rounds,options.adaptive,
                                                   available,micros[0],micros[1]);
                unsigned end=s.draft_offset+next.size();
                run_mtp(parallel?1:min(available,3u),0,s.draft_offset,end);
                return 0u;
            }
#include "rattle/proposal_window.inc"
        };
        auto propose_tokens=[&](unsigned requested,unsigned available){
            return proposal_window(requested,available,vision!=nullptr);
        };
        double draft_time;
        int prev;
        optional<A> target;
        optional<A> scores,window;
        unsigned verified=0;
        bool cost=use_cost,adaptive=options.adaptive && !dmtp,adapted=!weights.adapters.empty(),greedy=options.greedy();
        vector<int> block,retained;
        int last_keep=0;
        auto joint_window=[&]{return s.wide_verification;};
        auto block_rows=[&]{
            draft_time=seconds(cycle);
            auto n=input.size();
            stats.rounds[n-1]++;
            if(!s.wide_verification && n>rattle::model::decode_rows) block.swap(input);
            return n;
        };
        auto matches_boundary=[&](unsigned end){return next.back()==block.at(end);};
        auto retain_segment=[&]{retained.swap(next);};
        auto target_rows=[&](int first,int end){
            if(!block.empty()) input.assign(block.begin()+first,block.begin()+end);
            if(flash) stats.flash_segments++;
            verified=0;
            window.reset();
            prev=s.prev;
            bool fused=greedy && !adapted && input.size()>1 && options.thinking_budget<0;
            target=s.forward(input,input.size()>1,{},fused?&window:nullptr);
            next.clear();
        };
        auto head_ids=[&]{
            auto ids=native::Head::get(weights).run(weights,*target,true,window?&*window:nullptr);
            if(window){
                verified=ids[input.size()];
                if(!verified || verified>input.size()) throw runtime_error("Invalid verified prefix");
                ++stats.gpu_windows;
            }
            next.assign(ids,ids+(window?verified:input.size()));
        };
        auto head_scores=[&]{
            auto& projection=native::Head::get(weights);
            projection.run(weights,*target,false);
            scores=projection.logits;
        };
        auto adapter_ids=[&]{
            auto ids=native::top_tokens(s.predict(*target,weights.root));
            gbr::eval(ids);
            next.assign(ids.data<uint32_t>(),ids.data<uint32_t>()+input.size());
        };
        auto adapter_scores=[&]{scores=s.predict(*target,weights.root);};
        auto confirm_window=[&]{
            last_keep=verified?verified:options.generation_window(input,scores,next,proposals);
            next.resize(last_keep);
            return last_keep;
        };
        auto settle_rows=[&](int keep){return s.settle(input,keep,prev);};
        auto record_lookup=[&](int proposed,int accepted){
            stats.lookup_drafted+=proposed;
            stats.lookup_accepted+=accepted;
        };
        auto observe_rows=[&](int drafted){
            if(!retained.empty()) next.insert(next.begin(),retained.begin(),retained.end());
            head.observe(next,drafted,!weights.adapters.empty());
        };
        auto record_depth=[&](unsigned index,unsigned hit){
            stats.mtp_trials[index]++;
            stats.mtp_hits[index]+=hit;
        };
        auto record_acceptance=[&](int drafted,int accepted){
            stats.drafted+=drafted;
            stats.accepted+=accepted;
        };
        auto external_active=[&]{return bool(flash);};
        auto commit_external=[&](int keep){flash->commit(s.flash_layers,keep,false);};
        auto finish_round=[&](int drafted,int keep,int proposed){
            double elapsed=seconds(cycle);
            stats.draft_s+=draft_time;
            stats.verify_s+=elapsed-draft_time;
            if(dmtp && drafted>0){
                if(parallel) stats.dmtp_rounds++;
                else stats.mtp_rounds++;
                auto& us=micros[parallel];
                unsigned sample=unsigned(elapsed*1e6/keep);
                us=us?(us*3+sample)/4:sample;
            }
            hidden=rows(*target,0,last_keep);
            if(dmtp) return;
            bool cost=use_cost;
            auto cost_sample=[&](int accepted){budget.record(drafted,accepted,elapsed);};
            auto depth_sample=[&](int accepted){policy.record(drafted,accepted,elapsed);};
#include "rattle/draft_feedback.inc"
        };
        auto deliver_row=[&](unsigned row){
            current=next[row];
            return send_token(current);
        };
#include "rattle/decode_round.inc"
    };
#include "rattle/generation_loop.inc"
    if(flash) flash->finish();
    stats.total=seconds(start);
    return stats;
}
