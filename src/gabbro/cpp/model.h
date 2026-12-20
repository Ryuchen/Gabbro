#pragma once
#include "ane.h"
#include "gdn.h"
#include "gdn_prompt.h"
#include "embedding.h"
#include "ple.h"
#include "hc.h"
#include "metal_projection.h"
#include "draft_projection.h"
#include "draft_hc.h"
#include "qsa.h"
#include "rattle_state.h"
#include "metal_attention.h"
#include "prompt_attention.h"
#include "split_attention.h"
#include "indexed_attention.h"
#include "attention_ops.h"
#include "verify.h"
#include "graph.h"
#include "vision.h"

struct Cache {
    optional<A> conv, state, keys, values, index;
    static A extend(optional<A>& slot,const A& x,int axis,int offset,bool reserve,const optional<A>& position=nullopt){
        if(!slot){
            slot=x;
            return *slot;
        }
        auto shape=slot->shape(),end=x.shape();
        end[axis]+=offset;
        if(!reserve && shape[axis]==offset) shape[axis]=end[axis];
        else shape[axis]=max(shape[axis],((end[axis]+127)/128)*128);
        slot=A(shape,x.dtype(),make_shared<native::CacheWrite>(),{*slot,x,position?*position:A(offset)});
        if(position || shape==end) return *slot;
        return gbr::slice(*slot,gbr::Shape(end.size(),0),end);
    }
};

// All recurrent, PLE and attention state belongs to one generation.
struct Session {
    bool packed_kv=false;
    bool capture_flash=false;
    vector<A> flash_layers;
    const Weights& w;
    const Vision* vision=nullptr;
    Cache layers[40];
    struct LayerPlan {
        unique_ptr<replay::Graph> projections,body;
    };
    LayerPlan graphs[40][4];
    int captures=0,replays=0,fused=0,hot_hits=0,overlaps=0;

    optional<A> ple_state,position;
    DraftProjection* accelerator=nullptr;
    bool shared_expert=false;
    int prompt_length=0,radix_rows=0;
    Cache draft_cache;
    int draft_offset=0;
    bool verifying=false;
    vector<vector<A>> history;
    vector<A> windows;
    int offset=0,prev=248044,older=248044;
    explicit Session(const Weights& weights):w(weights){}

    bool decode_window(int n) const {
        return offset>=prompt_length && (n==1 || (verifying && n>=2 && n<=4));
    }
    pair<A,A> mix(const string& p,const A& h,bool inject=true) const {
        if(h.shape(0)<=4 && w.adapters.empty() && p.starts_with(w.root)){
            return native::mix_layer(w,p,decode_window(h.shape(0))?h:gbr::contiguous(h),inject);
        }
        auto streams=hc::grouped_norm(h,w.prepared.at(p+"hc_norm.weight"));
        auto x=gbr::reshape(streams,{-1,8192});
        if(!inject){
            auto low=hc::activate(w.linear(p+"input_mix_weight_down",x));
            return {hc::final_mix(x,w.linear(p+"input_mix_weight_up",low)),halfval(0)};
        }
        auto down=p+"input_mix_weight_down",gate=p+"block_inject_weight";
        auto projections=[&]() -> pair<A,A>{
            // The 260-output QMM rounds differently from 256 + 4 on prompt
            // matrices. Only co-project the validated 1–4 row decode windows.
            if(x.shape(0)<=4 && w.formats.contains(p+"packed_hc") &&
               !w.adapters.contains(down) && !w.adapters.contains(gate)){
                auto proj=gbr::split(w.linear(p+"packed_hc",x),gbr::Shape{w.at(down+".weight").shape(0)},1);
                return {proj[0],gbr::contiguous(proj[1])};
            }
            return {w.linear(down,x),w.linear(gate,x)};
        };
        auto [low,scales]=projections();
        auto up=w.linear(p+"input_mix_weight_up",hc::activate(low));
        return hc::combine(x,up,scales);
    }
    static A write(const A& h,const A& branch,const A& scale){
        return native::residual(gbr::contiguous(h),gbr::contiguous(branch),scale);
    }
    A ple(const string& p,const A& h,const A& emb){

        int n=h.shape(0);
        auto project=[&](const string& key){
            if(decode_window(n) && w.adapters.empty()) return native::project(w,p+key,emb);
            return w.linear(p+key,emb,verifying);
        };
        auto gated=native::ple_gate(h,project("key_proj"),project("value_proj"),
            w.prepared.at(p+"norm_query.weight"),w.prepared.at(p+"norm_key.weight"));
        static const A empty_prefix(vector<gbr::float16_t>(9*8192).begin(),{9,8192},gbr::float16);
        auto prefix=ple_state?*ple_state:empty_prefix;
        auto out=native::ple_convolution(h,gated,w.prepared.at(p+"norm_conv.weight"),prefix,w.at(p+"conv1d.weight"));
        if(verifying) windows.push_back(out[1]);
        ple_state=n>4?out[1]:rows(out[1],n,n+9);
        return out[0];
    }
    A recurrent(const string& p,const A& x,Cache& cache,vector<A>& checkpoints){
        auto project=[&](const string& name,const A& input,bool verify){
            if(decode_window(input.shape(0)) && w.adapters.empty())
                return native::project(w,p+name,input);
            return w.linear(p+name,input,verify);
        };
        auto [qkv,z,a,b]=w.gdn8 && x.shape(0)==1 && decode_window(1) && w.adapters.empty()
            ? native::gdn_inputs8(w,p,x)
            : array<A,4>{project("in_proj_qkv",x,verifying),project("in_proj_z",x,verifying),
                         project("in_proj_a",x,false),project("in_proj_b",x,false)};
        // The kernels only read these initial values. Each session owns the outputs.
        static const A empty_conv(vector<gbr::float16_t>(3*8192).begin(),{3,8192},gbr::float16);
        static const A empty_state(vector<float>(32*128*128).begin(),{1,32,128,128},gbr::float32);
        auto previous=cache.conv?*cache.conv:empty_conv;
        if(verifying && !decode_window(x.shape(0))) windows.insert(windows.end(),{previous,qkv});
        auto& log_a=w.at(p+"A_log");
        auto& bias=w.at(p+"dt_bias");
        if(!cache.state) cache.state=empty_state;
        auto gates=native::activations(log_a,a,bias,b);
        if(decode_window(x.shape(0))){
            auto result=native::recurrent(qkv,previous,w.at(p+"conv1d.weight"),gates[0],gates[1],
                                          *cache.state,z,w.at(p+"norm.weight"));
            cache.conv=result[0];
            if(verifying) checkpoints={previous,qkv};
            cache.state=result[1];
            return project("out_proj",result[2],verifying);
        }
        auto& decay=gates[0];
        auto& beta=gates[1];
        auto parts=gdn_inputs(qkv,previous,w.at(p+"conv1d.weight"));
        auto q=parts[0],k=parts[1],v=parts[2];
        cache.conv=parts[3];
        auto result=offset<prompt_length
            ? native::prompt_delta(q,k,v,decay,beta,*cache.state)
            : gdn_update(q,k,v,decay,beta,*cache.state,verifying?&history.emplace_back():nullptr);
        cache.state=result[1];
        auto& y=result[0];
        return w.linear(p+"out_proj",gdn_output(y,z,w.at(p+"norm.weight")),verifying);
    }
    A heads(const A& x,int count,int width) const {
        return gbr::transpose(gbr::reshape(x,{1,-1,count,width}),{0,2,1,3});
    }
    A rotate(const A& x,int offset,int stride=1,const optional<A>& pos=nullopt) const {
        if(vision) return vision->rotate(x,offset,stride);
        return native::rope(pos?x:gbr::contiguous(x),native::rope_frequencies(),pos?*pos:A(offset),stride);
    }
    optional<A> selection(const string& p,const A& qk,Cache& cache,int offset,int capacity,const optional<A>& pos){
        bool planned=pos.has_value();
        int n=qk.shape(0),len=offset+n,blocks=len/4;
        auto proj=gbr::split(qk,gbr::Shape{512},1);
        auto& scale=w.prepared.at(p+"k_layernorm.weight");
        cache.index=native::append_index(cache.index,proj[1],pos?*pos:A(offset),capacity,vision?nullptr:&scale);
        if(blocks<=512) return nullopt;
        auto qnorm=native::rms<4,640,128>(qk,w.prepared.at(p+"q_layernorm.weight"));
        auto q=rotate(qnorm,offset,1,pos?*pos:A(offset));
        auto keys=rows(*cache.index,8,8+capacity/4);
        // Multimodal positions depend on the image grid, not just the block ID.
        if(vision) keys=native::rms(keys,scale);
        keys=gbr::reshape(keys,{1,1,keys.shape(0),128});
        if(vision) keys=rotate(keys,0,4,A(0));
        auto score=native::score(q,keys);
        if(n<=4) return native::partition_index(score,planned?*pos:A(offset),capacity,native::partitions(len));
        radix_rows+=n;
        if(offset>=2048 && n>=16){
            return gbr::reshape(native::top_blocks(score,offset,true),{1,1,n,512});
        }
        return native::sparse_mask(score,A(offset),len);
    }
    A attention_residual(const string& p,const A& x,Cache& cache,const A& h,const A& scale){
        int n=x.shape(0);
        // Bound attention scratch space independently of the MoE batch.
        if(n<=1024) return write(h,attend_range(p,x,cache,offset),scale);
        vector<A> parts;
        for(int i=0;i<n;){
            int start=offset+i;
            int width=start<2048?2048-start:(start<8192?4096:1024);
            int end=min(n,i+width);
            parts.push_back(attend_range(p,rows(x,i,end),cache,start));
            i=end;
        }
        if(parts.size()==1) return write(h,parts.front(),scale);
        return native::chunk_residual(h,parts,scale);
    }
    A attend_range(const string& p,const A& x,Cache& cache,int offset){
        auto gated=attend_projected(p,w.linear(p+"q_proj",x,verifying),
            w.linear(p+"k_proj",x),w.linear(p+"v_proj",x),w.linear(p+"indexer.index_qk_proj",x),
            cache,offset,nullopt);
        return w.linear(p+"o_proj",gated,verifying);
    }
    A attend_projected(const string& p,const A& query,const A& key,const A& value,
                       const A& index,Cache& cache,int offset,const optional<A>& pos){
        bool planned=pos.has_value();
        auto normalized=native::rms<16,8192,512>(query,w.prepared.at(p+"q_norm.weight"));
        auto start=pos?*pos:A(offset);
        auto q=rotate(normalized,offset,1,start);
        auto knorm=native::rms<2,512,256>(key,w.prepared.at(p+"k_norm.weight"));
        auto k=rotate(knorm,offset,1,start);
        auto v=heads(value,2,256);
        bool reserve=planned || (verifying && offset>=16384);
        auto fresh=k;
        k=Cache::extend(cache.keys,packed_kv?native::pack_kv(k):k,2,offset,reserve,pos);
        v=Cache::extend(cache.values,packed_kv?native::pack_kv(v):v,2,offset,reserve,pos);
        auto mask=selection(p+"indexer.",index,cache,offset,k.shape(2),pos);
        int n=query.shape(0);
        if(n<=4){
            auto y=native::attention(q,k,v,mask,offset+n,start);
            return native::attention_gate(query,y);
        }
        if(n==2048 && offset==0)
            return native::attention_gate(query,native::full_prompt_attention(q,fresh,value));
        if(mask && mask->dtype()==gbr::uint32){
            auto y=native::indexed_attention(q,k,v,*mask,offset);
            return native::attention_gate(query,y);
        }
        auto y=!packed_kv && !mask && n<=8 && k.shape(2)>=128?native::split_prompt_attention(q,k,v):
            native::prompt_attention(q,k,offset || packed_kv?v:value,mask);
        return native::attention_gate(query,y);
    }
    A moe(const string& p,const A& x,bool offload=false) const {
        int n=x.shape(0);
        bool planned=decode_window(n) && w.adapters.empty() && p.starts_with(w.root);
        auto logits=!w.adapters.empty()?w.linear(p+"gate",x,verifying):
            planned?native::router(x,w.at(p+"gate.weight")):native::prompt_router(x,w.at(p+"gate.weight"));
        bool target=n<=4 && p.starts_with(w.root);
        if(target) return native::experts(w,p,planned?x:gbr::contiguous(x),logits);
        auto [idx,scores]=verify::route(logits);
        auto routed=w.routed(p+"switch_mlp.",x,idx,scores);
        auto name=p+"shared_expert.";
        auto gated=[&]{
            if(offload && n>=32) return native::expert_swiglu(accelerator->project_shared(w,x,routed));
            return native::expert_swiglu(w.linear(name+"gate_proj",x),w.linear(name+"up_proj",x));
        };
        auto shared=w.linear(name+"down_proj",gated());
        return native::mix_experts(routed,shared,w.linear(p+"shared_expert_gate",x));
    }
    // Restore every state at the accepted prefix, including the PLE convolution.
    int settle(const vector<int>& input,int keep,int first){
        rattle::Commit plan{};
        rattle::settle(offset,input.size(),keep,first,input.data(),plan);
        offset=plan.offset;
        prev=plan.prev;
        older=plan.older;
        if(plan.restore){
            size_t window=0,layer=0;
            for(int i=0;i<40;i++){
                auto& c=layers[i];
                if(i==1) ple_state=rows(windows.at(window++),plan.ple,plan.ple+9);
                if(i%4==3){
                    // KV and QSA use the accepted offset. The next write replaces rejected rows.
                    continue;
                }else{
                    c.conv=native::accepted_history(windows.at(window),windows.at(window+1),keep);
                    window+=2;
                    c.state=history.at(layer++).at(plan.checkpoint);
                }
            }
        }
        history.clear();
        windows.clear();
        verifying=false;
        return plan.accepted;
    }
    A predict(const A& h,const string& prefix) const {
        return w.linear("language_model.lm_head",mix(prefix+"hyper_connection_mixer.",h,false).first,verifying);
    }
    A draft_attention(const string& p,const A& x,Cache& cache,int start){
        auto gated=attend_projected(p,w.linear(p+"q_proj",x),
            w.linear(p+"k_proj",x),w.linear(p+"v_proj",x),
            w.linear(p+"indexer.index_qk_proj",x),cache,start,A(start));
        return w.linear(p+"o_proj",gated);
    }
    A draft(const vector<int>& next,const A& hidden,Cache& cache,int start,const vector<A>& previous={}){
        bool offload=accelerator && (!accelerator->prompt_only || start<prompt_length);
        bool planned=!vision && w.adapters.empty() && next.size()<=4 && start+int(next.size())>=prompt_length;
        A ids(next.begin(),{int(next.size())},gbr::int32);
        for(int id:next) if(id<0 || id>=248320) throw invalid_argument("Invalid draft token");
        auto input=native::token_streams<1>(w,ids);
        auto h=native::draft_input(w,hidden,input,offload?accelerator:nullptr,start<prompt_length,previous);
        string p="mtp.layers.0.";
        auto mixer=[&](const string& name,const A& input){
            return planned?native::draft_mix(w,name,input,true):mix(name,input);
        };
        auto [x,scale]=mixer(p+"attn_hyper_connection.",h);
        int target=offset;
        offset=start;
        h=planned?native::residual(h,draft_attention(p+"self_attn.",x,cache,start),scale):
                  attention_residual(p+"self_attn.",x,cache,h,scale);
        offset=target;
        auto [in,gate]=mixer(p+"mlp_hyper_connection.",h);
        auto out=planned && !(shared_expert && offload)?
            native::experts(w,p+"mlp.",in,native::prompt_router(in,w.at(p+"mlp.gate.weight"))):
            moe(p+"mlp.",in,shared_expert && offload);
        return planned?native::residual(h,out,gate):write(h,out,gate);
    }
    // Attention positions, page lengths and QSA masks must be rebound between
    // the two static programs. Capturing them would replay the first offset.
    A layer(const string& p,int i,A h){
        auto& cache=layers[i];
        bool linear=i%4!=3;
        auto combine=[&](const A& branch,const A& scale){
            if(decode_window(h.shape(0)) && w.adapters.empty())
                return native::residual(h,branch,scale);
            return write(h,branch,scale);
        };
        vector<A> checkpoints;
        auto finish=[&]{
            if(checkpoints.empty()) return;
            windows.insert(windows.end(),checkpoints.begin(),checkpoints.end());
            auto states=gbr::split(*cache.state,h.shape(0),0);
            history.emplace_back(states.begin(),states.end()-1);
            cache.state=states.back();
        };
        auto attend=[&]{
            auto [x,scale]=mix(p+"attn_hyper_connection.",h);
            h=linear?combine(recurrent(p+"linear_attn.",x,cache,checkpoints),scale):
                     attention_residual(p+"self_attn.",x,cache,h,scale);
        };
        int n=h.shape(0);
        // The last prompt row and the first decode step have the same shape
        // but use different GDN primitives. Only record generation graphs.
        bool trace=offset>0 && decode_window(n);
        auto& plan=graphs[i][trace?n-1:0];
        auto& program=plan.body;
        vector<A> args;
        bool split=!linear && trace && w.adapters.empty();
        if(split){
            vector<A> front;
            auto prefix=p+"self_attn.";
            if(plan.projections) front=plan.projections->run({h});
            else{
                auto [x,scale]=mix(p+"attn_hyper_connection.",h);
                front.push_back(scale);
                for(auto key:{"q_proj","k_proj","v_proj","indexer.index_qk_proj"})
                    front.push_back(native::project(w,prefix+key,x));
                plan.projections=make_unique<replay::Graph>(vector<A>{h},front);
            }
            auto gated=attend_projected(prefix,front[1],front[2],front[3],front[4],cache,offset,position);
            args={front[0],gated};
        }else if(!linear) attend();
        if(trace){
            args.push_back(h);
            if(linear) args.insert(args.end(),{*cache.conv,*cache.state});
            if(program){
                auto out=program->run(args);
                if(linear){
                    cache.conv=out[1];
                    cache.state=out[2];
                    if(verifying){
                        checkpoints={args[1],out[3]};
                        finish();
                    }
                }
                replays++;
                return out.front();
            }
        }
        if(linear) attend();
        if(split) h=combine(native::project(w,p+"self_attn.o_proj",args[1]),args[0]);
        auto [in,gate]=mix(p+"mlp_hyper_connection.",h);
        h=combine(moe(p+"mlp.",in),gate);
        if(trace){
            vector<A> out{h};
            if(linear){
                out.insert(out.end(),{*cache.conv,*cache.state});
                if(verifying) out.push_back(checkpoints[1]);
            }
            program=make_unique<replay::Graph>(args,out);
            captures++;
        }
        finish();
        return h;
    }
    struct ModelPlan {
        int capacity=0,parts=0;
        bool sparse=false;
        unique_ptr<replay::Graph> program;
        size_t window_count=0;
    };
    array<ModelPlan,4> plans;
    int model_replays=0;

    A prepare_ple(Weights::Packed packed){
        prev=packed.prev;
        older=packed.older;
        hot_hits+=packed.hits;
        return native::ple_rows(w,packed);
    }

    A forward(const vector<int>& ids,bool verify=false){
        verifying=verify;
        int n=int(ids.size()),end=offset+n;
        position.emplace(offset);
        for(int id:ids)
            if(id<0 || id>=248320) throw invalid_argument("Invalid embedding ID");
        A tokens(ids.begin(),{n},gbr::int32);
        auto& plan=plans[decode_window(n)?n-1:0];
        vector<A> inputs;
        vector<optional<A>*> slots;
        int capacity=layers[3].keys?layers[3].keys->shape(2):0;
        flash_layers.clear();
        bool record=!capture_flash && decode_window(n) && !vision && w.adapters.empty() &&
            capacity>=end && capacity%128==0 && graphs[0][n-1].body;
        if(record){
            slots.reserve(1+size(layers)*2+size(layers)/4);
            slots.push_back(&ple_state);
            for(auto& cache:layers){
                if(cache.state) slots.insert(slots.end(),{&cache.conv,&cache.state});
                else slots.insert(slots.end(),{&cache.keys,&cache.values,&cache.index});
            }
            inputs.reserve(3+slots.size());
            inputs.insert(inputs.end(),{tokens,*position,prepare_ple(w.read_rows(ids,prev,older))});
            for(auto slot:slots) inputs.push_back(slot->value());
            int parts=native::partitions(end);
            bool sparse=end/4>512;
            if(plan.program && plan.capacity==capacity && plan.parts==parts && plan.sparse==sparse){
                auto out=plan.program->run(inputs);
                size_t next=1;
                for(auto slot:slots) *slot=out.at(next++);
                if(verifying){
                    windows.assign(out.begin()+next,out.begin()+next+plan.window_count);
                    next+=plan.window_count;
                    while(next<out.size()){
                        history.emplace_back(out.begin()+next,out.begin()+next+n-1);
                        next+=n-1;
                    }
                }
                offset=end;
                model_replays++;
                replays+=40;
                fused+=40;
                return out.front();
            }
            plan={capacity,parts,sparse,nullptr};
        }
        future<Weights::Packed> pending;
        if(n>=32){
            pending=async(launch::async,[this,&ids,p=prev,o=older]{return w.read_rows(ids,p,o);});
            overlaps++;
        }
        auto h=vision?vision->streams(native::token_streams<1>(w,tokens),offset):native::token_streams(w,tokens);
        for(int i=0;i<40;i++){
            auto p=w.root+"layers."+to_string(i)+".";
            if(i==1){
                if(pending.valid()) gbr::async_eval({h});
                auto emb=record?inputs[2]:prepare_ple(pending.valid()?pending.get():w.read_rows(ids,prev,older));
                h=ple(p+"ple.",h,emb);
            }
            h=layer(p,i,h);
            if(capture_flash && i>=19 && i<=35 && i%4==3)
                flash_layers.push_back(mix(w.root+"hyper_connection_mixer.",h,false).first);
            if(n<=4) fused++;
            if(!record && n>1 && i%4==3) gbr::async_eval({h});
        }
        if(record){
            vector<A> outputs{h};
            for(auto slot:slots) outputs.push_back(slot->value());
            outputs.insert(outputs.end(),windows.begin(),windows.end());
            for(auto& checkpoints:history) outputs.insert(outputs.end(),checkpoints.begin(),checkpoints.end());
            plan.window_count=windows.size();
            plan.program=make_unique<replay::Graph>(inputs,outputs);
        }
        offset=end;
        return h;
    }
};
