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
        shape[axis]=rattle::rattle_cache_capacity(shape[axis],offset,end[axis],reserve);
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
    static constexpr unsigned depth=Weights::depth;
    Cache layers[depth];
    struct LayerPlan {
        unique_ptr<replay::Graph> projections,body;
    };
    LayerPlan graphs[depth][4];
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
        return rattle::rattle_decode_window(unsigned(offset), unsigned(prompt_length), unsigned(n), unsigned(verifying));
    }
    pair<A,A> mix(const string& p,const A& h,bool inject=true) const {
        int n=h.shape(0);
        bool planned=w.adapters.empty() && p.starts_with(w.root);
        auto short_mix=[&](const A& input,bool injection){
            return native::mix_layer(w,p,decode_window(n)?input:gbr::contiguous(input),injection);
        };
        auto normalize_streams=[&](const A& input){
            return gbr::reshape(hc::grouped_norm(input,w.prepared.at(p+"hc_norm.weight")),{-1,8192});
        };
        auto down=p+"input_mix_weight_down",gate=p+"block_inject_weight";
        auto down_active=[&](const A& x){return w.linear(down,x,false,true);};
        auto up_projection=[&](const A& x){return w.linear(p+"input_mix_weight_up",x);};
        auto final_mix=[](const A& x,const A& gates){return pair{hc::final_mix(x,gates),halfval(0)};};
        auto can_pack=[&]{
            return w.formats.contains(p+"packed_hc") && !w.adapters.contains(down) && !w.adapters.contains(gate);
        };
        auto project_pair=[&](const A& x){
            auto proj=gbr::split(w.linear(p+"packed_hc",x),gbr::Shape{w.at(down+".weight").shape(0)},1);
            return pair{hc::activate(proj[0]),gbr::contiguous(proj[1])};
        };
        auto project_separate=[&](const A& x){return pair{down_active(x),w.linear(gate,x)};};
        auto low_projection=[](const pair<A,A>& parts){return parts.first;};
        auto blend=[](const A& x,const A& gates,const pair<A,A>& parts){return hc::combine(x,gates,parts.second);};
#include "rattle/hyper_connection.inc"
    }
    static A write(const A& h,const A& branch,const A& scale){
        return native::residual(gbr::contiguous(h),gbr::contiguous(branch),scale);
    }
    A ple(const string& p,const A& h,const A& emb){
        unsigned n=h.shape(0);
        bool verify=verifying;
        static const A empty_prefix(vector<gbr::float16_t>(9*8192).begin(),{9,8192},gbr::float16);
        auto prefix=ple_state?*ple_state:empty_prefix;
        auto project=[&](const string& key,const A& input){
            if(decode_window(n) && w.adapters.empty()) return native::project(w,p+key,input);
            return w.linear(p+key,input,verify);
        };
        auto key_projection=[&](const A& input){return project("key_proj",input);};
        auto value_projection=[&](const A& input){return project("value_proj",input);};
        auto gate=[&](const A& x,const A& k,const A& v){
            return native::ple_gate(x,k,v,w.prepared.at(p+"norm_query.weight"),w.prepared.at(p+"norm_key.weight"));
        };
        auto temporal=[&](const A& x,const A& gated,const A& old){
            return native::ple_convolution(x,gated,w.prepared.at(p+"norm_conv.weight"),old,w.at(p+"conv1d.weight"));
        };
        auto checkpoint=[&](const vector<A>& out){windows.push_back(out[1]);};
        auto save_window=[&](const vector<A>& out,int first,int count){
            ple_state=first?rows(out[1],first,first+count):out[1];
        };
        auto output=[](const vector<A>& out){return out[0];};
#include "rattle/ple.inc"
    }
    array<A,4> projections(const string& p,const A& x,bool linear,bool planned) const {
        unsigned width=x.shape(0);
        bool eight_bit=w.gdn8;
        auto project=[&](const string& name,const A& input,bool verify=false){
            if(planned) return native::project(w,p+name,input);
            return w.linear(p+name,input,verify);
        };
        auto packed_inputs=[&](const A& in){return native::gdn_inputs8(w,p,in);};
        auto project_qkv=[&](const A& in){return project("in_proj_qkv",in,verifying);};
        auto project_z=[&](const A& in){return project("in_proj_z",in,verifying);};
        auto project_a=[&](const A& in){return project("in_proj_a",in);};
        auto project_b=[&](const A& in){return project("in_proj_b",in);};
        auto project_q=[&](const A& in){return project("q_proj",in,verifying);};
        auto project_k=[&](const A& in){return project("k_proj",in);};
        auto project_v=[&](const A& in){return project("v_proj",in);};
        auto project_index=[&](const A& in){return project("indexer.index_qk_proj",in);};
        auto bundle=[](const A& a,const A& b,const A& c,const A& d){return array<A,4>{a,b,c,d};};
#include "rattle/projections.inc"
    }
    A recurrent(const string& p,const A& x,Cache& cache,vector<A>& checkpoints){
        bool decode=decode_window(x.shape(0)),prompt=offset<prompt_length,verify=verifying;
        bool planned=decode && w.adapters.empty();
        static const A empty_conv(vector<gbr::float16_t>(3*8192).begin(),{3,8192},gbr::float16);
        static const A empty_state(vector<float>(32*128*128).begin(),{1,32,128,128},gbr::float32);
        auto previous=cache.conv?*cache.conv:empty_conv;
        auto state=cache.state?*cache.state:empty_state;
        using Inputs=array<A,4>;
        auto project_inputs=[&](const A& in){return projections(p,in,true,planned);};
        auto& conv=w.at(p+"conv1d.weight");
        auto& log_a=w.at(p+"A_log");
        auto& bias=w.at(p+"dt_bias");
        auto remember=[&](const A& old,const Inputs& in,bool step){
            if(step) checkpoints={old,in[0]};
            else windows.insert(windows.end(),{old,in[0]});
        };
        auto recurrent_step=[&](const Inputs& in,const A& old,const A& st){
            auto out=native::recurrent(in[0],old,conv,log_a,in[2],bias,in[3],st,in[1],w.at(p+"norm.weight"));
            if(verify && decode && in[0].shape(0)>1)
                checkpoints.insert(checkpoints.end(),{st,out[3],out[5],out[4]});
            return out;
        };
        auto convolution=[&](const Inputs& in,const A& old){return gdn_inputs(in[0],old,conv,log_a,in[2],bias,in[3]);};
        auto prompt_delta=[](const vector<A>& parts,const A& st){
            return native::prompt_delta(parts[0],parts[1],parts[2],parts[4],parts[5],st);
        };
        auto delta_update=[&](const vector<A>& parts,const A& st){
            return gdn_update(parts[0],parts[1],parts[2],parts[4],parts[5],st,verify?&history.emplace_back():nullptr);
        };
        auto save_conv=[&](const vector<A>& out,unsigned slot){cache.conv=out.at(slot);};
        auto save_state=[&](const vector<A>& out){cache.state=out[1];};
        auto norm_gate=[&](const vector<A>& out,const Inputs& in){return gdn_output(out[0],in[1],w.at(p+"norm.weight"));};
        auto output_step=[&](const vector<A>& out){
            if(planned) return native::project(w,p+"out_proj",out[2]);
            return w.linear(p+"out_proj",out[2],verify);
        };
        auto output_prompt=[&](const A& out){return w.linear(p+"out_proj",out,verify);};
#include "rattle/gdn.inc"
    }
    A heads(const A& x,int count,int width) const {
        return gbr::transpose(gbr::reshape(x,{1,-1,count,width}),{0,2,1,3});
    }
    A rotate(const A& x,int offset,int stride=1,const optional<A>& pos=nullopt) const {
        if(vision) return vision->rotate(x,offset,stride);
        return native::rope(pos?x:gbr::contiguous(x),native::rope_frequencies(),pos?*pos:A(offset),stride);
    }
    template<int Heads,int Row,int Pitch>
    A rotary_norm(const A& x,const A& weight,int offset,const A& start) const {
        if(vision) return vision->rotate(native::rms<Heads,Row,Pitch>(x,weight),offset,1);
        return native::rms<Heads,Row,Pitch>(x,weight,start);
    }
    optional<A> selection(const string& p,const A& qk,Cache& cache,int offset,int capacity,const optional<A>& pos){
        bool multimodal=vision!=nullptr;
        unsigned start=offset,n=qk.shape(0);
        int len=offset+qk.shape(0);
        auto& scale=w.prepared.at(p+"k_layernorm.weight");
        auto append_index=[&](const A& input){
            auto proj=gbr::split(input,gbr::Shape{512},1);
            cache.index=native::append_index(cache.index,proj[1],pos?*pos:A(offset),capacity,vision?nullptr:&scale);
            return *cache.index;
        };
        auto no_mask=[]{return optional<A>{};};
        auto index_query=[&](const A& input){
            return rotary_norm<4,640,128>(input,w.prepared.at(p+"q_layernorm.weight"),offset,pos?*pos:A(offset));
        };
        auto key_rows=[&](const A& index){return rows(index,8,8+capacity/4);};
        auto key_norm=[&](const A& k){return native::rms(k,scale);};
        auto key_heads=[](const A& k){return gbr::reshape(k,{1,1,k.shape(0),128});};
        auto rotate_keys=[&](const A& k){return rotate(k,0,4,A(0));};
        auto scores=native::score;
        auto partition=[&](const A& score){
            return native::partition_index(score,pos?*pos:A(offset),capacity,native::partitions(len));
        };
        auto count_rows=[&](int count){radix_rows+=count;};
        auto top_blocks=[&](const A& score){
            return gbr::reshape(native::top_blocks(score,offset,true),{1,1,qk.shape(0),512});
        };
        auto sparse_mask=[&](const A& score){
            return native::sparse_mask(score,A(offset),len);
        };
#include "rattle/selection.inc"
    }
    A attention_residual(const string& p,const A& x,Cache& cache,const A& h,const A& scale,int offset){
        int n=x.shape(0);
        vector<A> parts;
        auto attend_all=[&]{return write(h,attend_range(p,x,cache,offset),scale);};
        auto attend_part=[&](int begin,int end,int position){
            parts.push_back(attend_range(p,rows(x,begin,end),cache,position));
        };
        auto single_result=[&]{return write(h,parts.front(),scale);};
        auto combine_parts=[&]{return native::chunk_residual(h,parts,scale);};
#include "rattle/attention_chunks.inc"
    }
    A attend_range(const string& p,const A& x,Cache& cache,int offset){
        auto [q,k,v,index]=projections(p,x,false,false);
        auto gated=attend_projected(p,q,k,v,index,cache,offset,nullopt);
        return w.linear(p+"o_proj",gated,verifying);
    }
    A attend_projected(const string& p,const A& query,const A& key,const A& value,
                       const A& index,Cache& cache,int offset,const optional<A>& pos){
        auto start=pos?*pos:A(offset);
        bool reserve=pos.has_value() || (verifying && offset>=16384),packed=packed_kv;
        unsigned n=query.shape(0);
        auto rotary_query=[&](const A& x){return rotary_norm<16,8192,512>(x,w.prepared.at(p+"q_norm.weight"),offset,start);};
        auto rotary_key=[&](const A& x){return rotary_norm<2,512,256>(x,w.prepared.at(p+"k_norm.weight"),offset,start);};
        auto value_heads=[&](const A& x){return heads(x,2,256);};
        auto append=[&](optional<A>& slot,const A& x){
            return Cache::extend(slot,packed?native::pack_kv(x):x,2,offset,reserve,pos);
        };
        auto append_keys=[&](const A& x){return append(cache.keys,x);};
        auto append_values=[&](const A& x){return append(cache.values,x);};
        auto select_mask=[&](const A& idx,const A& k){return selection(p+"indexer.",idx,cache,offset,k.shape(2),pos);};
        auto small=[&](const A& q,const A& k,const A& v,const optional<A>& mask){
            return native::attention(q,k,v,mask,offset+n,start);
        };
        auto full=native::full_prompt_attention;
        auto indexed=[](const optional<A>& mask){return mask && mask->dtype()==gbr::uint32;};
        auto sparse=[&](const A& q,const A& k,const A& v,const optional<A>& mask){
            return native::indexed_attention(q,k,v,mask.value(),offset);
        };
        auto can_split=[](const optional<A>& mask,const A& k){return !mask && k.shape(2)>=128;};
        auto split_heads=native::split_prompt_attention;
        auto prompt_heads=native::prompt_attention;
        auto gate_heads=native::attention_gate;
#include "rattle/attention.inc"
    }
    A moe(const string& p,const A& x,bool offload=false,const optional<pair<A,A>>& residual=nullopt) const {
        unsigned n=x.shape(0);
        bool target=p.starts_with(w.root),planned=decode_window(n) && w.adapters.empty() && target;
        auto route_logits=[&](const A& input,bool fast){
            if(!w.adapters.empty()) return w.linear(p+"gate",input,verifying);
            auto& weight=w.at(p+"gate.weight");
            return fast?native::router(input,weight):native::prompt_router(input,weight);
        };
        auto fused_experts=[&](const A& input,const A& logits,bool fast){
            return native::experts(w,p,fast?input:gbr::contiguous(input),logits,residual);
        };
        auto top_experts=verify::route;
        auto routed_experts=[&](const A& input,const pair<A,A>& routes){
            return w.routed(p+"switch_mlp.",input,routes.first,routes.second);
        };
        auto shared_ane=[&](const A& input,const vector<A>& routed){
            return native::expert_swiglu(accelerator->project_shared(w,input,routed[0]));
        };
        auto shared_gpu=[&](const A& input){
            auto name=p+"shared_expert.";
            return native::expert_swiglu(w.linear(name+"gate_proj",input),w.linear(name+"up_proj",input));
        };
        auto shared_down=[&](const A& gated){return w.linear(p+"shared_expert.down_proj",gated);};
        auto shared_gate=[&](const A& input){return w.linear(p+"shared_expert_gate",input);};
        auto combine_experts=native::combine_routes;
#include "rattle/experts.inc"
    }
    bool has_ple(unsigned i) const {return w.blocks[i].ple;}
    bool is_attention(unsigned i) const {return !w.blocks[i].linear;}

    // KV and QSA use the accepted offset. The next write replaces rejected rows.
    int settle(const vector<int>& input,int keep,int first){
        rattle::Commit plan{};
        rattle::settle(offset,input.size(),keep,first,input.data(),plan);
        offset=plan.offset;
        prev=plan.prev;
        older=plan.older;
        if(plan.restore){
            auto first_row=plan.ple,checkpoint=plan.checkpoint;
            auto restore_ple=[&](unsigned window,int first,int count){
                ple_state=rows(windows.at(window),first,first+count);
            };
            auto restore_conv=[&](unsigned i,unsigned previous,unsigned current,int accepted){
                layers[i].conv=native::accepted_history(windows.at(previous),windows.at(current),accepted);
            };
            auto restore_delta=[&](unsigned i,unsigned layer,unsigned index){
                layers[i].state=history.at(layer).at(index);
            };
#include "rattle/restore.inc"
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
    A draft(const vector<int>& next,const A& hidden,Cache& cache,unsigned start,const vector<A>& previous={}){
        for(int id:next) if(id<0 || id>=248320) throw invalid_argument("Invalid draft token");
        return draft_rows(A(next.begin(),{int(next.size())},gbr::int32),hidden,cache,start,previous);
    }
    A draft_rows(const A& ids,const A& hidden,Cache& cache,unsigned start,const vector<A>& previous={}){
        unsigned width=ids.shape(0),prompt_length=this->prompt_length;
        bool offload=accelerator && (!accelerator->prompt_only || start<prompt_length);
        bool multimodal=vision!=nullptr,adapted=!w.adapters.empty(),shared=shared_expert && offload;
        auto draft_input=[&](bool prompt){
            auto input=native::token_streams<1>(w,ids);
            return native::draft_input(w,hidden,input,offload?accelerator:nullptr,prompt,previous);
        };
        string p="mtp.layers.0.";
        auto draft_mixer=[&](const A& input,bool mlp,bool planned){
            auto name=p+(mlp?"mlp_hyper_connection.":"attn_hyper_connection.");
            return planned?native::draft_mix(w,name,input,true):mix(name,input);
        };
        auto projected_attention=[&](const pair<A,A>& mixed){
            return draft_attention(p+"self_attn.",mixed.first,cache,start);
        };
        auto prompt_residual=[&](const A& h,const pair<A,A>& mixed){
            return attention_residual(p+"self_attn.",mixed.first,cache,h,mixed.second,start);
        };
        auto fused_draft=[&](const A& h,const pair<A,A>& mixed){
            auto logits=native::prompt_router(mixed.first,w.at(p+"mlp.gate.weight"));
            return native::experts(w,p+"mlp.",mixed.first,logits,pair{h,mixed.second});
        };
        auto draft_moe=[&](const pair<A,A>& mixed,bool ane){return moe(p+"mlp.",mixed.first,ane);};
        auto draft_residual=[](const A& h,const A& branch,const pair<A,A>& mixed){
            return native::residual(h,branch,mixed.second);
        };
        auto draft_write=[](const A& h,const A& branch,const pair<A,A>& mixed){
            return write(h,branch,mixed.second);
        };
#include "rattle/draft.inc"
    }
    // Attention positions, page lengths and QSA masks must be rebound between
    // the two static programs. Capturing them would replay the first offset.
    A layer(const string& p,int i,A h){
        auto& cache=layers[i];
        bool linear=w.blocks[i].linear;
        auto residual=[&](const A& h,const A& branch,const A& scale){
            if(decode_window(h.shape(0)) && w.adapters.empty())
                return native::residual(h,branch,scale);
            return write(h,branch,scale);
        };
        vector<A> checkpoints;
        auto finish=[&]{
            if(checkpoints.empty()) return;
            windows.insert(windows.end(),checkpoints.begin(),checkpoints.begin()+2);
            auto& states=history.emplace_back();
            // Lazy prefix states are evaluated only when a proposal is rejected.
            for(int keep=1;keep<h.shape(0);keep++)
                states.push_back(native::recover_state(checkpoints[2],checkpoints[3],checkpoints[4],checkpoints[5],keep));
        };
        auto mix_attention=[&](const A& input){return mix(p+"attn_hyper_connection.",input);};
        auto mix_mlp=[&](const A& input){return mix(p+"mlp_hyper_connection.",input);};
        auto mixed_scale=[](const pair<A,A>& mixed){return mixed.second;};
        auto run_gdn=[&](const pair<A,A>& mixed){return recurrent(p+"linear_attn.",mixed.first,cache,checkpoints);};
        auto run_attention=[&](const A& input,const pair<A,A>& mixed){
            return attention_residual(p+"self_attn.",mixed.first,cache,input,mixed.second,offset);
        };
        auto expert_output=[&](const A& hidden,const pair<A,A>& mixed){
            if(decode_window(hidden.shape(0)) && w.adapters.empty())
                return moe(p+"mlp.",mixed.first,false,pair{hidden,mixed.second});
            return residual(hidden,moe(p+"mlp.",mixed.first),mixed.second);
        };
        int n=h.shape(0);
        // The last prompt row and the first decode step have the same shape
        // but use different GDN primitives. Only record generation graphs.
        bool trace=offset>0 && decode_window(n);
        auto& plan=graphs[i][trace?n-1:0];
        auto& program=plan.body;
        vector<A> args;
        bool split=!linear && trace && w.adapters.empty();
        bool recorded=bool(program);
        auto project_heads=[&](const A& input){
            if(plan.projections) return plan.projections->run({input});
            auto [x,scale]=mix_attention(input);
            auto [q,k,v,index]=projections(p+"self_attn.",x,false,true);
            vector<A> front{scale,q,k,v,index};
            plan.projections=make_unique<replay::Graph>(vector<A>{input},front);
            return front;
        };
        auto bind_attention=[&](const vector<A>& front){
            auto gated=attend_projected(p+"self_attn.",front[1],front[2],front[3],front[4],cache,offset,position);
            args={front[0],gated};
        };
        auto bind_hidden=[&](const A& input){args.push_back(input);};
        auto bind_state=[&]{args.insert(args.end(),{*cache.conv,*cache.state});};
        auto replay_body=[&]{
            auto out=program->run(args);
            replays++;
            return out;
        };
        auto restore_state=[&](const vector<A>& out){
            cache.conv=out[1];
            cache.state=out[2];
            if(verifying){
                checkpoints={args[1],out[3]};
                if(n>1) checkpoints.insert(checkpoints.end(),{args[2],out[4],out[5],out[6]});
                finish();
            }
        };
        auto hidden_output=[](const vector<A>& out){return out.front();};
        auto project_output=[&]{return native::project(w,p+"self_attn.o_proj",args[1]);};
        auto bound_scale=[&]{return args[0];};
        auto capture_body=[&](const A& result,bool recurrent){
            vector<A> out{result};
            if(recurrent){
                out.insert(out.end(),{*cache.conv,*cache.state});
                if(verifying){
                    out.push_back(checkpoints[1]);
                    if(n>1) out.insert(out.end(),checkpoints.begin()+3,checkpoints.end());
                }
            }
            program=make_unique<replay::Graph>(args,out);
            captures++;
        };
#include "rattle/layer.inc"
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
        bool decode=decode_window(n);
        auto& plan=plans[decode?n-1:0];
        vector<A> inputs;
        vector<optional<A>*> slots;
        int capacity=layers[3].keys?layers[3].keys->shape(2):0;
        flash_layers.clear();
        enum class Action { Eager, Capture, Reuse };
        auto graph_action=[&]{
            bool flash=capture_flash,multimodal=vision!=nullptr,adapted=!w.adapters.empty();
            auto layer_ready=[&]{return bool(graphs[0][n-1].body);};
            auto graph_ready=[&]{return bool(plan.program);};
            auto graph_capacity=[&]{return plan.capacity;};
            auto graph_parts=[&]{return plan.parts;};
            auto graph_sparse=[&]{return plan.sparse;};
            auto eager=[]{return Action::Eager;};
            auto reuse=[]{return Action::Reuse;};
            auto capture=[&](int parts,bool sparse){
                plan={capacity,parts,sparse,nullptr};
                return Action::Capture;
            };
#include "rattle/graph_action.inc"
        };
        auto action=graph_action();
        bool record=action!=Action::Eager;
        bool reuse=action==Action::Reuse;
        unsigned width=n;
        auto bind_graph=[&]{
            slots.reserve(1+size(layers)*2+size(layers)/4);
            auto bind_ple=[&]{slots.push_back(&ple_state);};
            auto bind_recurrent=[&](unsigned i){
                slots.insert(slots.end(),{&layers[i].conv,&layers[i].state});
            };
            auto bind_kv=[&](unsigned i){
                slots.insert(slots.end(),{&layers[i].keys,&layers[i].values,&layers[i].index});
            };
#include "rattle/graph_slots.inc"
            inputs.reserve(3+slots.size());
            inputs.insert(inputs.end(),{tokens,*position,prepare_ple(w.read_rows(ids,prev,older))});
            for(auto slot:slots) inputs.push_back(slot->value());
        };
        auto replay_graph=[&]{
            auto out=plan.program->run(inputs);
            auto publish_slot=[&](size_t i,size_t output){*slots[i]=out.at(output);};
            auto publish_windows=[&](size_t begin,size_t end){windows.assign(out.begin()+begin,out.begin()+end);};
            auto publish_history=[&](size_t begin,size_t end){history.emplace_back(out.begin()+begin,out.begin()+end);};
            auto graph_unpack=[&](size_t slots,size_t windows,size_t outputs){
#include "rattle/graph_unpack.inc"
            };
            graph_unpack(slots.size(),plan.window_count,out.size());
            model_replays++;
            replays+=depth;
            fused+=depth;
            return out.front();
        };
        future<Weights::Packed> pending;
        auto overlap_ple=[&]{
            pending=async(launch::async,[this,&ids,p=prev,o=older]{return w.read_rows(ids,p,o);});
            overlaps++;
        };
        auto stack=[&](const A& input){
            auto inject_ple=[&](unsigned i,const A& h){
                if(pending.valid()) gbr::async_eval({h});
                auto emb=record?inputs[2]:prepare_ple(pending.valid()?pending.get():w.read_rows(ids,prev,older));
                return ple(w.root+"layers."+to_string(i)+".ple.",h,emb);
            };
            auto run_layer=[&](unsigned i,const A& h){return layer(w.root+"layers."+to_string(i)+".",i,h);};
            auto flash_tap=[&](unsigned i){return w.blocks[i].flash;};
            auto capture_hidden=[&](const A& h){
                flash_layers.push_back(mix(w.root+"hyper_connection_mixer.",h,false).first);
            };
            auto submit=[](const A& h){gbr::async_eval({h});};
#include "rattle/stack.inc"
        };
        auto run_stack=[&]{
            return stack(vision?vision->streams(native::token_streams<1>(w,tokens),offset):native::token_streams(w,tokens));
        };
        auto count_fused=[&]{fused+=depth;};
        auto save_graph=[&](const A& h){
            vector<A> outputs{h};
            for(auto slot:slots) outputs.push_back(slot->value());
            outputs.insert(outputs.end(),windows.begin(),windows.end());
            for(auto& checkpoints:history) outputs.insert(outputs.end(),checkpoints.begin(),checkpoints.end());
            plan.window_count=windows.size();
            plan.program=make_unique<replay::Graph>(inputs,outputs);
        };
        auto advance_offset=[&]{offset=end;};
#include "rattle/model_pass.inc"
    }
};
