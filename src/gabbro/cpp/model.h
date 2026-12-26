#pragma once
#include <span>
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

inline A position_input(const optional<A>& position,int offset){
    bool positioned=position.has_value();
    auto position_tensor=[&]{return *position;};
    auto scalar_position=[&]{return A(offset);};
#include "rattle/position_input.inc"
}

struct Cache {
    optional<A> conv, state, keys, values, index;
    static A extend(optional<A>& slot,const A& x,int axis,int offset,bool reserve,const optional<A>& position=nullopt){
        bool present=bool(slot),positioned=bool(position);
        int length=x.shape(axis);
        auto current=[&]{return slot->shape(axis);};
        auto seed=[&]{slot=x;};
        auto append=[&](int capacity){
            auto shape=slot->shape();
            shape[axis]=capacity;
            slot=A(shape,x.dtype(),make_shared<native::CacheWrite>(),{*slot,x,position_input(position,offset)});
        };
        auto full_view=[&]{return *slot;};
        auto prefix_view=[&](int length){
            auto end=x.shape();
            end[axis]=length;
            return gbr::slice(*slot,gbr::Shape(end.size(),0),end);
        };
#include "rattle/cache_extend.inc"
    }
};

// All recurrent, PLE and attention state belongs to one generation.
struct Session {
    struct Segment {
        Session& state;
        int begin,end;
    };
    vector<Segment> segments;
    template<class F>
    A per_sequence(F compute) const {
        vector<A> outputs;
        for(auto [state,begin,end]:segments)
            outputs.push_back(compute(state,begin,end));
        return gbr::concatenate(outputs,0);
    }
    bool packed_kv=false;
    bool capture_flash=false,capture_dmtp=false,wide_verification=false;
    vector<A> flash_layers;
    function<void(const vector<A>&)> prepare_flash;
    const Weights& w;
    const Vision* vision=nullptr;
    static constexpr unsigned depth=Weights::depth;
    Cache layers[depth];
    struct LayerPlan {
        unique_ptr<replay::Graph> projections,body;
    };
    LayerPlan graphs[depth][rattle::model::verification_rows];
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
    int offset=0,prev=Weights::stop_id,older=Weights::stop_id;
    explicit Session(const Weights& weights):w(weights){}

    bool decode_window(int n) const {
        return rattle::rattle_decode_window(unsigned(offset), unsigned(prompt_length), unsigned(n), unsigned(verifying),
                                            wide_verification?rattle::model::verification_rows:rattle::model::decode_rows);
    }
    pair<A,A> mix(const string& p,const A& h,bool inject=true) const {
        int n=h.shape(0);
        // Projection reduction order depends on the original sequence length.
        if(!segments.empty()){
            vector<A> gates;
            auto values=per_sequence([&](Session& s,int begin,int end){
                auto [value,scale]=s.mix(p,rows(h,begin,end));
                gates.push_back(gbr::reshape(scale,{end-begin,-1}));
                return value;
            });
            return {values,gbr::reshape(gbr::concatenate(gates,0),{n,rattle::model::streams,1})};
        }
        bool adapted=!w.adapters.empty(),target=p.starts_with(w.root);
        bool decode=decode_window(n);
        auto dense_input=[](const A& input){return gbr::contiguous(input);};
        auto short_mix=[&](const A& input,bool injection){return native::mix_layer(w,p,input,injection);};
        auto normalize_streams=[&](const A& input,int width){
            return gbr::reshape(hc::grouped_norm(input,w.prepared.at(p+"hc_norm.weight")),{-1,width});
        };
        auto down=p+rattle::model::mix_parts[0],gate=p+rattle::model::mix_parts[2];
        auto down_active=[&](const A& x){return w.linear(down,x,false,true);};
        auto up_projection=[&](const A& x){return w.linear(p+rattle::model::mix_parts[1],x);};
        auto final_mix=[](const A& x,const A& gates){return pair{hc::final_mix(x,gates),halfval(0)};};
        auto has_packed=[&]{return w.formats.contains(p+rattle::model::packed_mix);};
        auto down_adapter=[&]{return w.adapters.contains(down);};
        auto gate_adapter=[&]{return w.adapters.contains(gate);};
        auto project_pair=[&](const A& x,int axis){
            return gbr::split(w.linear(p+rattle::model::packed_mix,x),gbr::Shape{w.at(down+".weight").shape(0)},axis);
        };
        auto select_projection=[](const vector<A>& parts,unsigned slot){return parts.at(slot);};
        auto activate_projection=hc::activate;
        auto gate_projection=[&](const A& x){return w.linear(gate,x);};
        auto make_pair=[](const A& low,const A& injection){return pair{low,injection};};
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
        bool present=ple_state.has_value();
        auto cached_prefix=[&]{return *ple_state;};
        auto empty_prefix=[](int rows,int width){
            static const A value(vector<gbr::float16_t>(rows*width).begin(),{rows,width},gbr::float16);
            return value;
        };
        bool planned=rattle::rattle_layer_projection(decode_window(n),!w.adapters.empty());
        auto key_step=[&](const A& input){return native::project(w,p+"key_proj",input);};
        auto value_step=[&](const A& input){return native::project(w,p+"value_proj",input);};
        auto key_projection=[&](const A& input){return w.linear(p+"key_proj",input,verify);};
        auto value_projection=[&](const A& input){return w.linear(p+"value_proj",input,verify);};
        auto gate=[&](const A& x,const A& k,const A& v){
            return native::ple_gate(x,k,v,w.prepared.at(p+"norm_query.weight"),w.prepared.at(p+"norm_key.weight"));
        };
        auto temporal=[&](const A& x,const A& gated,const A& old){
            return native::ple_convolution(x,gated,w.prepared.at(p+"norm_conv.weight"),old,w.at(p+"conv1d.weight"),verify);
        };
        auto checkpoint=[&](const vector<A>& out,unsigned slot){windows.push_back(out.at(slot));};
        auto save_prefix=[&](const vector<A>& out,unsigned slot){ple_state=out.at(slot);};
        auto save_window=[&](const vector<A>& out,unsigned slot,int first,int end){
            ple_state=rows(out.at(slot),first,end);
        };
        auto output=[](const vector<A>& out,unsigned slot){return out.at(slot);};
#include "rattle/ple.inc"
    }
    array<A,4> projections(const string& p,const A& x,bool linear,bool planned,bool verify) const {
        unsigned width=x.shape(0);
        bool eight_bit=w.gdn8;
        constexpr auto& weights=rattle::model::projection_names;
        auto packed_inputs=[&](const A& in){return native::gdn_inputs8(w,p,in);};
        auto project_step=[&](const A& in,unsigned i){return native::project(w,p+weights[i],in);};
        auto project_rows=[&](const A& in,unsigned i,bool check){return w.linear(p+weights[i],in,check);};
        auto bundle=[](const A& a,const A& b,const A& c,const A& d){return array<A,4>{a,b,c,d};};
#include "rattle/projections.inc"
    }
    A recurrent(const string& p,const A& x,Cache& cache,vector<A>& checkpoints){
        unsigned width=x.shape(0);
        bool decode=decode_window(width),prompt=offset<prompt_length,verify=verifying;
        bool planned=rattle::rattle_layer_projection(decode,!w.adapters.empty());
        bool has_conv=cache.conv.has_value(),has_state=cache.state.has_value();
        auto cached_conv=[&]{return *cache.conv;};
        auto cached_state=[&]{return *cache.state;};
        auto empty_conv=[](int rows,int columns){
            static const A value(vector<gbr::float16_t>(rows*columns).begin(),{rows,columns},gbr::float16);
            return value;
        };
        auto empty_state=[](int batch,int heads,int width){
            static const A value(vector<float>(batch*heads*width*width).begin(),{batch,heads,width,width},gbr::float32);
            return value;
        };
        using Inputs=array<A,4>;
        auto project_inputs=[&](const A& in){return projections(p,in,true,planned,verify);};
        auto& conv=w.at(p+"conv1d.weight");
        auto& log_a=w.at(p+"A_log");
        auto& bias=w.at(p+"dt_bias");
        auto projected_input=[](const Inputs& in,unsigned slot){return in.at(slot);};
        auto checkpoint_inputs=[&](const A& old,const A& qkv){checkpoints={old,qkv};};
        auto append_window=[&](const A& old,const A& qkv){windows.insert(windows.end(),{old,qkv});};
        auto recurrent_step=[&](const A& qkv,const A& old,const A& st,const A& a,const A& b,const A& z){
            return native::recurrent(qkv,old,conv,log_a,a,bias,b,st,z,w.at(p+"norm.weight"));
        };
        auto remember_delta=[&](const A& st,const vector<A>& out,unsigned key,unsigned decay,unsigned factors){
            checkpoints.insert(checkpoints.end(),{st,out[key],out[decay],out[factors]});
        };
        auto convolution=[&](const A& qkv,const A& old,const A& a,const A& b){
            return gdn_inputs(qkv,old,conv,log_a,a,bias,b);
        };
        auto select_parts=[](const vector<A>& parts,unsigned q,unsigned k,unsigned v,unsigned decay,unsigned beta){
            return vector<A>{parts.at(q),parts.at(k),parts.at(v),parts.at(decay),parts.at(beta)};
        };
        auto prompt_delta=[](const vector<A>& parts,const A& st){
            return native::prompt_delta(parts[0],parts[1],parts[2],parts[3],parts[4],st);
        };
        auto delta_update=[&](const vector<A>& parts,const A& st,bool checkpoint){
            return gdn_update(parts[0],parts[1],parts[2],parts[3],parts[4],st,checkpoint?&history.emplace_back():nullptr);
        };
        auto save_conv=[&](const vector<A>& out,unsigned slot){cache.conv=out.at(slot);};
        auto save_state=[&](const vector<A>& out,unsigned slot){cache.state=out.at(slot);};
        auto norm_gate=[&](const vector<A>& out,const A& z,unsigned slot){return gdn_output(out.at(slot),z,w.at(p+"norm.weight"));};
        auto planned_output=[&]{return planned;};
        auto step_value=[](const vector<A>& out,unsigned slot){return out.at(slot);};
        auto output_step=[&](const vector<A>& out,unsigned slot){return native::project(w,p+"out_proj",out.at(slot));};
        auto output_prompt=[&](const A& out){return w.linear(p+"out_proj",out,verify);};
#include "rattle/gdn.inc"
    }
    A heads(const A& x,int count,int width) const {
        return gbr::transpose(gbr::reshape(x,{1,-1,count,width}),{0,2,1,3});
    }
    A rotate(const A& x,int offset,int stride=1,const optional<A>& pos=nullopt) const {
        if(vision) return vision->rotate(x,offset,stride);
        bool positioned=pos.has_value();
        auto rotate_view=[&]{return native::rope(x,native::rope_frequencies(),*pos,stride);};
        auto rotate_contiguous=[&]{return native::rope(gbr::contiguous(x),native::rope_frequencies(),A(offset),stride);};
#include "rattle/attention_rotation.inc"
    }
    template<int Heads,int Row,int Pitch>
    A rotary_norm(const A& x,const A& weight,int offset,const A& start) const {
        if(vision) return vision->rotate(native::rms<Heads,Row,Pitch>(x,weight),offset,1);
        return native::rms<Heads,Row,Pitch>(x,weight,start);
    }
    optional<A> selection(const string& p,const A& qk,Cache& cache,int offset,int capacity,const optional<A>& pos){
        bool multimodal=vision!=nullptr;
        unsigned start=offset,n=qk.shape(0);
        bool joint=wide_verification && verifying;
        int len=offset+qk.shape(0);
        auto& scale=w.prepared.at(p+"k_layernorm.weight");
        auto append_index=[&](const A& input,int cut,int axis,unsigned slot){
            auto proj=gbr::split(input,gbr::Shape{cut},axis);
            cache.index=native::append_index(cache.index,proj.at(slot),position_input(pos,offset),capacity,vision?nullptr:&scale);
            return *cache.index;
        };
        auto no_mask=[]{return optional<A>{};};
        auto index_query=[&](const A& input){
            return rotary_norm<rattle::model::index_heads,rattle::model::index_row,rattle::model::index_pitch>(input,w.prepared.at(p+"q_layernorm.weight"),offset,position_input(pos,offset));
        };
        auto key_rows=[](const A& index,int first,int end){return rows(index,first,end);};
        auto key_norm=[&](const A& k){return native::rms(k,scale);};
        auto key_heads=[](const A& k,int width){return gbr::reshape(k,{1,1,k.shape(0),width});};
        auto rotate_keys=[&](const A& k){return rotate(k,0,4,A(0));};
        auto scores=native::score;
        auto partition=[&](const A& score,int parts){
            return native::partition_index(score,position_input(pos,offset),capacity,parts);
        };
        auto count_rows=[&](int count){radix_rows+=count;};
        auto top_blocks=[&](const A& score,int width){
            return gbr::reshape(native::top_blocks(score,offset,true),{1,1,qk.shape(0),width});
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
        auto [q,k,v,index]=projections(p,x,false,false,verifying);
        auto gated=attend_projected(p,q,k,v,index,cache,offset,nullopt);
        return w.linear(p+"o_proj",gated,verifying);
    }
    A attend_projected(const string& p,const A& query,const A& key,const A& value,
                       const A& index,Cache& cache,int offset,const optional<A>& pos){
        auto start=position_input(pos,offset);
        bool reserve=rattle::rattle_kv_reserve(pos.has_value(),verifying,offset),packed=packed_kv;
        unsigned n=query.shape(0);
        bool joint=wide_verification && verifying;
        auto rotary_query=[&](const A& x){return rotary_norm<rattle::model::query_heads,rattle::model::query_row,rattle::model::query_pitch>(x,w.prepared.at(p+"q_norm.weight"),offset,start);};
        auto rotary_key=[&](const A& x){return rotary_norm<rattle::model::kv_heads,rattle::model::kv_row,rattle::model::kv_pitch>(x,w.prepared.at(p+"k_norm.weight"),offset,start);};
        auto value_heads=[&](const A& x,int count,int width){return heads(x,count,width);};
        auto pack_kv=native::pack_kv;
        auto append_keys=[&](const A& x,int axis){return Cache::extend(cache.keys,x,axis,offset,reserve,pos);};
        auto append_values=[&](const A& x,int axis){return Cache::extend(cache.values,x,axis,offset,reserve,pos);};
        auto select_mask=[&](const A& idx,const A& k){return selection(p+"indexer.",idx,cache,offset,k.shape(2),pos);};
        auto small=[&](const A& q,const A& k,const A& v,const optional<A>& mask){
            return native::attention(q,k,v,mask,offset+n,start);
        };
        auto full=native::full_prompt_attention;
        auto indexed=[](const optional<A>& mask){return mask && mask->dtype()==gbr::uint32;};
        auto sparse=[&](const A& q,const A& k,const A& v,const optional<A>& mask){
            return native::indexed_attention(q,k,v,mask.value(),offset);
        };
        auto has_mask=[](const optional<A>& mask){return mask.has_value();};
        auto key_size=[](const A& k,int axis){return k.shape(axis);};
        auto split_heads=native::split_prompt_attention;
        auto prompt_heads=native::prompt_attention;
        auto gate_heads=native::attention_gate;
#include "rattle/attention.inc"
    }
    A moe(const string& p,const A& x,bool offload=false,const optional<pair<A,A>>& residual=nullopt,
          span<const Segment> packed={}) const {
        unsigned n=x.shape(0);
        auto project=[&](const A& input,auto apply){
            if(packed.empty()) return apply(input);
            vector<A> parts;
            for(auto [s,begin,end]:packed) parts.push_back(apply(rows(input,begin,end)));
            return gbr::concatenate(parts,0);
        };
        bool target=p.starts_with(w.root),decode=decode_window(n),adapted=!w.adapters.empty();
        auto route_adapter=[&](const A& input){return w.linear(p+"gate",input,verifying);};
        auto route_step=[&](const A& input){return native::router(input,w.at(p+"gate.weight"));};
        auto route_logits=[&](const A& input){return project(input,[&](const A& part){return native::prompt_router(part,w.at(p+"gate.weight"));});};
        auto dense_input=[](const A& input){return gbr::contiguous(input);};
        auto fused_experts=[&](const A& input,const A& logits){
            return native::experts(w,p,input,logits,residual);
        };
        auto top_experts=verify::route;
        auto routed_experts=[&](const A& input,const pair<A,A>& routes){
            return w.routed(p+"switch_mlp.",input,routes.first,routes.second);
        };
        auto shared_ane=[&](const A& input,const vector<A>& routed,unsigned slot){
            return native::expert_swiglu(accelerator->project_shared(w,input,routed.at(slot)));
        };
        auto gate_projection=[&](const A& input){return project(input,[&](const A& part){return w.linear(p+"shared_expert.gate_proj",part);});};
        auto up_projection=[&](const A& input){return project(input,[&](const A& part){return w.linear(p+"shared_expert.up_proj",part);});};
        auto shared_activation=native::expert_swiglu;
        auto shared_down=[&](const A& gated){return project(gated,[&](const A& part){return w.linear(p+"shared_expert.down_proj",part);});};
        auto shared_gate=[&](const A& input){return project(input,[&](const A& part){return w.linear(p+"shared_expert_gate",part);});};
        auto combine_experts=native::combine_routes;
#include "rattle/experts.inc"
    }
    bool has_ple(unsigned i) const {return w.blocks[i].ple;}
    bool is_attention(unsigned i) const {return !w.blocks[i].linear;}

    // KV and QSA use the accepted offset. The next write replaces rejected rows.
    int settle(const vector<int>& input,int keep,int first){
        rattle::Commit plan{};
        rattle::settle(offset,input.size(),keep,first,input.data(),plan);
        bool restore=plan.restore;
        unsigned accepted=plan.accepted;
        auto update_history=[&]{
            offset=plan.offset;
            prev=plan.prev;
            older=plan.older;
        };
        auto restore_states=[&]{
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
        };
        auto clear_checkpoints=[&]{history.clear();windows.clear();};
        auto end_verification=[&]{verifying=false;};
#include "rattle/generation_commit.inc"
    }
    A predict(const A& h,const string& prefix) const {
        return w.linear(w.head,mix(prefix+"hyper_connection_mixer.",h,false).first,verifying);
    }
    A draft_attention(const string& p,const A& x,Cache& cache,int start){
        auto [q,k,v,index]=projections(p,x,false,false,false);
        auto gated=attend_projected(p,q,k,v,index,cache,start,A(start));
        return w.linear(p+"o_proj",gated);
    }
    static void validate_ids(const vector<int>& ids,const char* error){
        auto count=ids.size();
        auto read_id=[&](unsigned i){return unsigned(ids[i]);};
        auto invalid_id=[&]{throw invalid_argument(error);};
#include "rattle/token_ids.inc"
    }
    A draft(const vector<int>& next,const A& hidden,Cache& cache,unsigned start,const vector<A>& previous={}){
        validate_ids(next,"Invalid draft token");
        return draft_rows(A(next.begin(),{int(next.size())},gbr::int32),hidden,cache,start,previous);
    }
    A draft_rows(const A& ids,const A& hidden,Cache& cache,unsigned start,const vector<A>& previous={}){
        unsigned width=ids.shape(0),prompt_length=this->prompt_length;
        bool offload=rattle::rattle_draft_offload(accelerator!=nullptr,accelerator && accelerator->prompt_only,start,prompt_length);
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
        int n=h.shape(0);
        unsigned rows=n,window=0;
        bool linear=w.blocks[i].linear,decode=decode_window(n),adapted=!w.adapters.empty();
        bool trace=false,split=false,fuse=false;
        auto select_window=[&](unsigned index,bool record,bool separate,bool fast){
            window=index;
            trace=record;
            split=separate;
            fuse=fast;
        };
#include "rattle/layer_window.inc"
        auto residual=native::residual;
        auto write_output=write;
        vector<A> checkpoints;
        auto finish=[&]{
            bool present=!checkpoints.empty();
            auto append_window=[&](unsigned i){windows.push_back(checkpoints[i]);};
            auto start_history=[&]{history.emplace_back();};
            auto recover=[&](unsigned state,unsigned key,unsigned decay,unsigned factors,int keep){
                history.back().push_back(native::recover_state(checkpoints[state],checkpoints[key],checkpoints[decay],checkpoints[factors],keep));
            };
#include "rattle/layer_checkpoints.inc"
        };
        auto mix_attention=[&](const A& input){return mix(p+"attn_hyper_connection.",input);};
        auto mix_mlp=[&](const A& input){return mix(p+"mlp_hyper_connection.",input);};
        auto mixed_scale=[](const pair<A,A>& mixed){return mixed.second;};
        auto run_gdn=[&](const pair<A,A>& mixed){
            auto name=p+"linear_attn.";
            if(segments.empty()) return recurrent(name,mixed.first,cache,checkpoints);
            return per_sequence([&](Session& s,int start,int end){
                return s.recurrent(name,::rows(mixed.first,start,end),s.layers[i],checkpoints);
            });
        };
        auto run_attention=[&](const A& input,const pair<A,A>& mixed){
            if(!segments.empty()){
                vector<A> parts;
                for(auto [s,start,end]:segments)
                    parts.push_back(s.attend_range(p+"self_attn.",::rows(mixed.first,start,end),s.layers[i],s.offset));
                return native::chunk_residual(input,parts,mixed.second);
            }
            return attention_residual(p+"self_attn.",mixed.first,cache,input,mixed.second,offset);
        };
        auto fused_output=[&](const A& hidden,const pair<A,A>& mixed){
            return moe(p+"mlp.",mixed.first,false,pair{hidden,mixed.second});
        };
        auto expert_branch=[&](const pair<A,A>& mixed){
            auto name=p+"mlp.";
            if(segments.empty()) return moe(name,mixed.first);
            // Preserve the matrix, row and fused expert paths selected by expert_layout and experts.
            size_t count=0;
            for(auto [s,start,end]:segments){
                if(end-start<=4 || (end-start<128 && end>=128)) break;
                ++count;
            }
            if(count==segments.size()) return moe(name,mixed.first,false,nullopt,segments);
            vector<A> outputs;
            if(count){
                auto prefix=span(segments).first(count);
                outputs.push_back(moe(name,::rows(mixed.first,0,prefix.back().end),false,nullopt,prefix));
            }
            for(auto [s,start,end]:span(segments).subspan(count))
                outputs.push_back(s.moe(name,::rows(mixed.first,start,end)));
            return gbr::concatenate(outputs,0);
        };
        auto& plan=graphs[i][window];
        auto& program=plan.body;
        vector<A> args;
        bool recorded=bool(program),projected=bool(plan.projections);
        auto replay_heads=[&](const A& input){return plan.projections->run({input});};
        auto capture_heads=[&](const A& input){
            auto [x,scale]=mix_attention(input);
            auto [q,k,v,index]=projections(p+"self_attn.",x,false,true,verifying);
            vector<A> front{scale,q,k,v,index};
            plan.projections=make_unique<replay::Graph>(vector<A>{input},front);
            return front;
        };
        auto bind_attention=[&](const vector<A>& front,unsigned scale,unsigned q,unsigned k,unsigned v,unsigned index){
            auto gated=attend_projected(p+"self_attn.",front.at(q),front.at(k),front.at(v),front.at(index),cache,offset,position);
            args={front.at(scale),gated};
        };
        auto bind_hidden=[&](const A& input){args.push_back(input);};
        auto bind_state=[&]{args.insert(args.end(),{*cache.conv,*cache.state});};
        auto replay_body=[&]{
            auto out=program->run(args);
            replays++;
            return out;
        };
        auto state_layout=[&](const vector<A>& out,bool restoring,auto state_window){
            auto restored_slots=[&](unsigned conv,unsigned state){cache.conv=out[conv];cache.state=out[state];};
#include "rattle/layer_state.inc"
        };
        auto restore_state=[&](const vector<A>& out){
            state_layout(out,true,[&](unsigned input,unsigned,unsigned output,unsigned count){
                checkpoints.push_back(args[input]);
                checkpoints.insert(checkpoints.end(),out.begin()+output,out.begin()+output+count);
            });
            finish();
        };
        auto hidden_output=[](const vector<A>& out,unsigned i){return out.at(i);};
        auto project_output=[&](unsigned i){return native::project(w,p+"self_attn.o_proj",args.at(i));};
        auto bound_scale=[&](unsigned i){return args.at(i);};
        auto capture_body=[&](const A& result,bool recurrent){
            vector<A> out{result};
            auto bind_conv=[&]{out.push_back(*cache.conv);};
            auto bind_state=[&]{out.push_back(*cache.state);};
            auto bind_checkpoints=[&]{
                state_layout(out,false,[&](unsigned,unsigned checkpoint,unsigned,unsigned count){
                    auto first=checkpoints.begin()+checkpoint;
                    out.insert(out.end(),first,first+count);
                });
            };
            auto record_body=[&]{
                program=make_unique<replay::Graph>(args,out);
                captures++;
            };
#include "rattle/layer_capture.inc"
        };
#include "rattle/layer.inc"
    }
    struct ModelPlan {
        int capacity=0,parts=0;
        bool sparse=false;
        unique_ptr<replay::Graph> program;
        size_t window_count=0;
    };
    array<ModelPlan,rattle::model::verification_rows> plans;
    int model_replays=0;

    A prepare_ple(Weights::Packed packed){
        prev=packed.prev;
        older=packed.older;
        hot_hits+=packed.hits;
        return native::ple_rows(w,packed);
    }

    future<Weights::Packed> prefetch_ple(const vector<int>& ids){
        overlaps++;
        return async(launch::async,[this,&ids,p=prev,o=older]{return w.read_rows(ids,p,o);});
    }

    A forward(const vector<int>& ids,bool verify=false,future<Weights::Packed> pending={},optional<A>* window=nullptr){
        verifying=verify;
        int n=int(ids.size()),end=offset+n;
        position.emplace(offset);
        if(!pending.valid()) validate_ids(ids,"Invalid embedding ID");
        A tokens(ids.begin(),{n},gbr::int32);
        if(window) window->emplace(tokens);
        bool decode=decode_window(n);
        ModelPlan* plan=nullptr;
        vector<A> inputs;
        vector<optional<A>*> slots;
        flash_layers.clear();
        enum class Action { Eager, Capture, Reuse };
        auto graph_action=[&]{
            bool flash=capture_flash,multimodal=vision!=nullptr,adapted=!w.adapters.empty();
            auto has_keys=[&](unsigned i){return layers[i].keys.has_value();};
            auto cache_extent=[&](unsigned i,int axis){return layers[i].keys->shape(axis);};
            auto layer_ready=[&](unsigned i,unsigned slot){return bool(graphs[i][slot].body);};
            auto select_plan=[&](unsigned slot){plan=&plans.at(slot);};
            auto graph_ready=[&]{return bool(plan->program);};
            auto graph_capacity=[&]{return plan->capacity;};
            auto graph_parts=[&]{return plan->parts;};
            auto graph_sparse=[&]{return plan->sparse;};
            auto eager=[]{return Action::Eager;};
            auto reuse=[]{return Action::Reuse;};
            auto capture=[&](int capacity,int parts,bool sparse){
                *plan={capacity,parts,sparse,nullptr};
                return Action::Capture;
            };
#include "rattle/graph_action.inc"
        };
        auto action=graph_action();
        bool record=action!=Action::Eager;
        bool reuse=action==Action::Reuse;
        unsigned width=n;
        auto bind_graph=[&]{
            auto reserve_inputs=[&](size_t states,size_t total){slots.reserve(states);inputs.reserve(total);};
            auto bind_tokens=[&]{inputs.push_back(tokens);};
            auto bind_position=[&]{inputs.push_back(*position);};
            auto bind_embedding=[&]{inputs.push_back(prepare_ple(w.read_rows(ids,prev,older)));};
            auto bind=[&](optional<A>& value){
                slots.push_back(&value);
                inputs.push_back(value.value());
            };
            auto bind_ple=[&]{bind(ple_state);};
            auto bind_conv=[&](unsigned i){bind(layers[i].conv);};
            auto bind_recurrent_state=[&](unsigned i){bind(layers[i].state);};
            auto bind_keys=[&](unsigned i){bind(layers[i].keys);};
            auto bind_values=[&](unsigned i){bind(layers[i].values);};
            auto bind_index=[&](unsigned i){bind(layers[i].index);};
#include "rattle/graph_slots.inc"
        };
        auto replay_graph=[&]{
            auto out=plan->program->run(inputs);
            auto publish_slot=[&](size_t i,size_t output){*slots[i]=out.at(output);};
            auto publish_windows=[&](size_t begin,size_t end){windows.assign(out.begin()+begin,out.begin()+end);};
            auto publish_history=[&](size_t begin,size_t end){history.emplace_back(out.begin()+begin,out.begin()+end);};
            auto graph_unpack=[&](size_t slots,size_t windows,size_t outputs){
#include "rattle/graph_unpack.inc"
            };
            graph_unpack(slots.size(),plan->window_count,out.size());
            model_replays++;
            replays+=depth;
            fused+=depth;
            return out.front();
        };
        bool prefetched=pending.valid();
        auto overlap_ple=[&]{if(segments.empty()) pending=prefetch_ple(ids);};
        auto stack=[&](const A& input){
            auto inject_ple=[&](unsigned i,const A& h){
                auto name=w.root+"layers."+to_string(i)+".ple.";
                if(!segments.empty()) return per_sequence([&](Session& s,int start,int end){
                    vector<int> tokens(ids.begin()+start,ids.begin()+end);
                    auto embedding=s.prepare_ple(w.read_rows(tokens,s.prev,s.older));
                    return s.ple(name,rows(h,start,end),embedding);
                });
                auto recorded_input=[&](unsigned slot){return inputs[slot];};
                auto submit_hidden=[&]{gbr::async_eval({h});};
                auto pending_input=[&]{return prepare_ple(pending.get());};
                auto read_input=[&]{return prepare_ple(w.read_rows(ids,prev,older));};
                auto embedding=[&](bool pending){
#include "rattle/ple_input.inc"
                };
                return ple(name,h,embedding(pending.valid()));
            };
            auto run_layer=[&](unsigned i,const A& h){
                auto name=w.root+"layers."+to_string(i)+".";
                if(capture_dmtp && i%10==1)
                    flash_layers.push_back(mix(name+"attn_hyper_connection.",h).first);
                return layer(name,i,h);
            };
            auto flash_tap=[&](unsigned i){return capture_dmtp?i+1==depth:bool(w.blocks[i].flash);};
            auto capture_hidden=[&](const A& h){
                flash_layers.push_back(mix(w.root+"hyper_connection_mixer.",h,false).first);
                if(flash_layers.size()==5 && offset<prompt_length) prepare_flash(flash_layers);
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
            auto append_slot=[&](size_t i){outputs.push_back(slots[i]->value());};
            auto append_windows=[&]{outputs.insert(outputs.end(),windows.begin(),windows.end());};
            auto append_history=[&](size_t i){outputs.insert(outputs.end(),history[i].begin(),history[i].end());};
            size_t count=slots.size(),histories=history.size();
#include "rattle/graph_pack.inc"
            plan->window_count=windows.size();
            plan->program=make_unique<replay::Graph>(inputs,outputs);
        };
        auto advance_offset=[&]{offset=end;};
#include "rattle/model_pass.inc"
    }
};
