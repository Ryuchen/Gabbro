#pragma once
#include "ane.h"
#include "gdn.h"
#include "embedding.h"
#include "ple.h"
#include "hc.h"
#include "metal_projection.h"
#include "draft_projection.h"
#include "draft_hc.h"
#include "qsa.h"
#include "metal_attention.h"
#include "attention_ops.h"
#include "verify.h"
#include "graph.h"
#include "vision.h"

struct Cache {
    optional<A> conv, state, keys, values, index;
    static A append(optional<A>& slot,const A& x,int axis){
        slot=slot?mx::concatenate({*slot,x},axis):x;
        return *slot;
    }
    static A extend(optional<A>& slot,const A& x,int axis,int offset,bool reserve,const optional<A>& position=nullopt){
        if(!slot) return append(slot,x,axis);
        if(reserve && x.shape(axis)<=4){
            auto shape=slot->shape(),end=x.shape();
            end[axis]+=offset;
            shape[axis]=max(shape[axis],((end[axis]+127)/128)*128);
            slot=A(shape,x.dtype(),make_shared<native::CacheWrite>(),{*slot,x,position?*position:A(offset)});
            if(position) return *slot;
            return mx::slice(*slot,mx::Shape(end.size(),0),end);
        }
        if(!reserve && slot->shape(axis)==offset) return append(slot,x,axis);
        auto end=x.shape();
        end[axis]+=offset;
        if(slot->shape(axis)<end[axis]){
            auto extra=x.shape();
            extra[axis]=((end[axis]+127)/128)*128-slot->shape(axis);
            slot=mx::concatenate({*slot,mx::zeros(extra,x.dtype())},axis);
        }
        mx::Shape start(end.size(),0);
        start[axis]=offset;
        slot=mx::slice_update(*slot,x,start,end);
        return mx::slice(*slot,mx::Shape(end.size(),0),end);
    }
};

// All recurrent, PLE and attention state belongs to one generation.
struct Session {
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
    A norm(const string& p,const A& x) const {
        return fp16(mx::fast::rms_norm(x,w.prepared.at(p+".weight"),1e-6));
    }
    A grouped(const string& p,const A& x) const {
        auto scale=mx::reshape(w.prepared.at(p+".weight"),{4,2048});
        if(x.dtype()==mx::float16) return hc::grouped_norm(x,scale);
        auto groups=mx::reshape(fp32(x),{-1,4,2048});
        return fp16(mx::fast::rms_norm(groups,nullopt,1e-6)*scale);
    }
    pair<A,A> mix(const string& p,const A& h,bool inject=true) const {
        if(h.shape(0)<=4 && w.adapters.empty() && p.starts_with(w.root)){
            if(inject && decode_window(h.shape(0))) return native::mix_layer(w,p,h);
            return hc::decode(w,p,h,inject);
        }
        auto streams=grouped(p+"hc_norm",h);
        auto x=mx::reshape(streams,{-1,8192});
        if(!inject){
            auto low=silu(w.linear(p+"input_mix_weight_down",x)*halfval(.25f));
            auto gates=mx::sigmoid(w.linear(p+"input_mix_weight_up",low));
            return {mx::mean(mx::reshape(gates,streams.shape())*streams,1),halfval(0)};
        }
        auto down=p+"input_mix_weight_down",gate=p+"block_inject_weight";
        auto projections=[&]() -> pair<A,A>{
            // The 260-output QMM rounds differently from 256 + 4 on prompt
            // matrices. Only co-project the validated 1–4 row decode windows.
            if(x.shape(0)<=4 && w.formats.contains(p+"packed_hc") &&
               !w.adapters.contains(down) && !w.adapters.contains(gate)){
                auto proj=mx::split(w.linear(p+"packed_hc",x),mx::Shape{w.at(down+".weight").shape(0)},1);
                return {proj[0],proj[1]};
            }
            return {w.linear(down,x),w.linear(gate,x)};
        };
        auto [low,scales]=projections();
        auto up=w.linear(p+"input_mix_weight_up",hc::activate(low));
        return hc::combine(x,up,scales);
    }
    static A write(const A& h,const A& branch,const A& scale){
        return hc::residual(h,branch,scale);
    }
    A convolution(const string& p,const A& x,optional<A>& state,int dilation){
        int history=3*dilation,n=x.shape(0);
        auto prefix=state?*state:mx::zeros({history,8192},x.dtype());
        auto seq=mx::concatenate({prefix,x},0);
        if(verifying) windows.push_back(seq);
        state=mx::contiguous(rows(seq,n,n+history));
        auto result=mx::conv1d(mx::expand_dims(seq,0),w.at(p+"conv1d.weight"),1,0,dilation,8192);
        return silu(mx::squeeze(result,0));
    }
    A ple(const string& p,const A& h,const A& emb){

        auto apply_gate=[&]{
            if(decode_window(h.shape(0)) && w.adapters.empty())
                return native::ple_gate(h,native::project(w,p+"key_proj",emb),native::project(w,p+"value_proj",emb),
                    w.prepared.at(p+"norm_query.weight"),w.prepared.at(p+"norm_key.weight"));
            auto keys=grouped(p+"norm_key",w.linear(p+"key_proj",emb,nullopt,verifying));
            auto q=grouped(p+"norm_query",h);
            auto gate=mx::sum(keys*q,-1,true)/halfval(sqrtf(2048));
            gate=mx::sign(gate)*mx::sqrt(mx::maximum(mx::abs(gate),halfval(1e-6)));
            auto val=mx::expand_dims(w.linear(p+"value_proj",emb,nullopt,verifying),1);
            return mx::reshape(mx::sigmoid(gate)*val,h.shape());
        };
        auto gated=apply_gate();
        int n=h.shape(0);
        if(decode_window(n)){
            auto prefix=ple_state?*ple_state:mx::zeros({9,8192},h.dtype());
            auto out=native::ple_convolution(h,gated,w.prepared.at(p+"norm_conv.weight"),prefix,w.at(p+"conv1d.weight"));
            if(verifying) windows.push_back(out[1]);
            ple_state=rows(out[1],n,n+9);
            return out[0];
        }
        auto x=mx::reshape(grouped(p+"norm_conv",gated),h.shape());
        return h+(gated+convolution(p,x,ple_state,3));
    }
    A recurrent(const string& p,const A& x,Cache& cache,vector<A>& checkpoints){
        auto project=[&](const string& name,const A& input,bool verify){
            if(decode_window(input.shape(0)) && w.adapters.empty())
                return native::project(w,p+name,input);
            return w.linear(p+name,input,nullopt,verify);
        };
        auto qkv=project("in_proj_qkv",x,verifying);
        auto previous=cache.conv?*cache.conv:mx::zeros({3,8192},mx::float16);
        if(verifying && !decode_window(x.shape(0))) windows.push_back(mx::concatenate({previous,qkv},0));
        auto a=project("in_proj_a",x,false),b=project("in_proj_b",x,false);
        auto& log_a=w.at(p+"A_log");
        auto& bias=w.at(p+"dt_bias");
        if(!cache.state) cache.state=mx::zeros({1,32,128,128},mx::float32);
        auto z=project("in_proj_z",x,verifying);
        if(decode_window(x.shape(0))){
            auto gates=native::activations(log_a,a,bias,b);
            auto result=native::recurrent(qkv,previous,w.at(p+"conv1d.weight"),gates[0],gates[1],
                                          *cache.state,z,w.at(p+"norm.weight"));
            cache.conv=result[0];
            if(verifying) checkpoints={previous,qkv};
            cache.state=result[1];
            return project("out_proj",result[2],verifying);
        }
        // Keep the FP16 softplus rounding of the compiled reference gate.
        static auto gate=mx::compile([](const vector<A>& args)->vector<A>{
            auto softplus=mx::logaddexp(args[1]+args[2],halfval(0));
            return {mx::exp(-mx::exp(fp32(args[0]))*softplus)};
        },true);
        auto decay=gate({log_a,a,bias})[0];
        auto beta=mx::sigmoid(b);
        auto parts=gdn_inputs(qkv,previous,w.at(p+"conv1d.weight"));
        auto q=parts[0],k=parts[1],v=parts[2];
        cache.conv=parts[3];
        auto result=offset<prompt_length
            ? mx::fast::gated_delta_update(q,k,v,mx::expand_dims(decay,0),mx::expand_dims(beta,0),cache.state)
            : gdn_update(q,k,v,decay,beta,*cache.state,verifying?&history.emplace_back():nullptr);
        cache.state=result[1];
        auto& y=result[0];
        return w.linear(p+"out_proj",gdn_output(y,z,w.at(p+"norm.weight")),nullopt,verifying);
    }
    A heads(const A& x,int count,int width) const {
        return mx::transpose(mx::reshape(x,{1,-1,count,width}),{0,2,1,3});
    }
    A rotate(const A& x,int offset,bool planned,int stride=1,const optional<A>& pos=nullopt) const {
        if(vision) return vision->rotate(x,offset,stride);
        static auto run=mx::fast::metal_kernel("text_rope",{"x","freq","offset","n"},{"y"},native::rope_body);
        // Round the positive power before taking its reciprocal, as in MRoPE.
        static const A freq=mx::reciprocal(mx::power(A(1e7f),mx::arange(32,mx::float32)/A(32.f)));
        if(planned) return native::rope(x,freq,pos?*pos:A(offset),stride);
        return run({x,freq,A(offset),A(x.shape(2))},{x.shape()},{x.dtype()},
                   {int(x.size()),1,1},{256,1,1},{{"WIDTH",x.shape(3)},{"STRIDE",stride}},nullopt,false,{})[0];
    }
    A attention_norm(const string& p,const A& x,bool planned) const {
        return planned?native::rms(x,w.prepared.at(p+".weight")):norm(p,x);
    }
    optional<A> selection(const string& p,const A& qk,Cache& cache,int offset,bool reserve,const optional<A>& pos){
        bool planned=pos.has_value();
        int n=qk.shape(0),len=offset+n,blocks=len/4;
        auto proj=mx::split(qk,mx::Shape{512},1);
        auto raw=Cache::extend(cache.index,proj[1],0,offset,reserve,pos);
        if(blocks<=512) return nullopt;
        auto qnorm=planned?native::rms<4,640,128>(qk,w.prepared.at(p+"q_layernorm.weight")):
            norm(p+"q_layernorm",heads(proj[0],4,128));
        auto q=rotate(qnorm,offset,planned,1,pos);
        auto pool=planned?native::pool_keys(raw):
            fp16(mx::mean(fp32(mx::reshape(rows(raw,0,blocks*4),{blocks,4,128})),1));
        auto keys=attention_norm(p+"k_layernorm",pool,planned);
        // Block positions are 0, 4, 8, ... in the uncompressed sequence.
        keys=mx::reshape(keys,{1,1,keys.shape(0),128});
        keys=rotate(keys,0,planned,4);
        if(planned) return native::sparse_mask(native::score(q,keys),*pos,raw.shape(0));
        auto score=mx::matmul(fp32(q),mx::swapaxes(fp32(keys),2,3));
        score=mx::reshape(mx::sum(mx::maximum(score,A(0.f)),1),{n,blocks})/A(sqrtf(128));
        if(offset>=16384 && n>=16){
            radix_rows+=n;
            auto top=qsa_top_blocks(score,offset);
            return mx::contiguous(mx::reshape(top,{1,1,n,512}));
        }
        auto ends=mx::reshape(mx::arange(offset+1,len+1),{n,1});
        auto complete=mx::floor_divide(ends,A(4));
        score=mx::where(mx::arange(blocks)<complete,score,A(-INFINITY));
        auto top=mx::slice(mx::argpartition(score,blocks-512,1),{0,blocks-512},{n,blocks});
        // At 16K the two- and three-row windows are faster with the MLX mask.
        if(n<=4 && (offset<16384 || n==1 || n==4))
            return qsa_decode_mask(top,offset);
        if(offset>=2048 && n>=16)
            return mx::contiguous(mx::reshape(top,{1,1,n,512}));
        auto hits=mx::put_along_axis(mx::zeros({n,blocks+1},mx::bool_),top,A(true),1);
        auto positions=mx::arange(len);
        auto selected=mx::take(hits,mx::floor_divide(positions,A(4)),1);
        auto tail=positions>=complete*A(4);
        auto mask=mx::logical_and(positions<ends,mx::logical_or(selected,tail));
        return mx::reshape(mask,{1,1,n,len});
    }
    A attention(const string& p,const A& x,Cache& cache){
        int n=x.shape(0);
        // Bound attention scratch space independently of the MoE batch.
        if(n<=1024) return attend_range(p,x,cache,offset);
        vector<A> parts;
        for(int i=0;i<n;){
            int start=offset+i;
            int width=start<2048?2048-start:(start<8192?4096:1024);
            int end=min(n,i+width);
            parts.push_back(attend_range(p,rows(x,i,end),cache,start));
            i=end;
        }
        return mx::concatenate(parts,0);
    }
    A attend_range(const string& p,const A& x,Cache& cache,int offset){
        auto gated=attend_projected(p,w.linear(p+"q_proj",x,nullopt,verifying),
            w.linear(p+"k_proj",x),w.linear(p+"v_proj",x),w.linear(p+"indexer.index_qk_proj",x),
            cache,offset,nullopt);
        return w.linear(p+"o_proj",gated,nullopt,verifying);
    }
    A attend_projected(const string& p,const A& query,const A& key,const A& value,
                       const A& index,Cache& cache,int offset,const optional<A>& pos){
        bool planned=pos.has_value();
        auto parts=mx::split(mx::reshape(query,{-1,16,512}),2,2);
        auto normalized=planned?native::rms<16,8192,512>(query,w.prepared.at(p+"q_norm.weight")):
            norm(p+"q_norm",heads(parts[0],16,256));
        auto q=rotate(normalized,offset,planned,1,pos);
        auto knorm=planned?native::rms<2,512,256>(key,w.prepared.at(p+"k_norm.weight")):
            norm(p+"k_norm",heads(key,2,256));
        auto k=rotate(knorm,offset,planned,1,pos);
        auto v=heads(value,2,256);
        bool reserve=planned || (verifying && offset>=16384);
        k=Cache::extend(cache.keys,k,2,offset,reserve,pos);
        v=Cache::extend(cache.values,v,2,offset,reserve,pos);
        auto mask=selection(p+"indexer.",index,cache,offset,reserve,pos);
        auto y=
            mask && mask->dtype()==mx::uint32 ?
                omlx::attention::sparse_gqa_attention(q,k,v,*mask,1.f/16,offset,72,64):
            planned?native::attention(q,k,v,mask,offset+query.shape(0),*pos):
            mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,mask?"":"causal",mask);
        if(planned) return native::attention_gate(query,y);
        y=mx::reshape(mx::swapaxes(y,1,2),{-1,4096});
        return y*mx::sigmoid(mx::reshape(parts[1],y.shape()));
    }
    A moe(const string& p,const A& x,bool offload=false) const {
        int n=x.shape(0);
        bool planned=decode_window(n) && w.adapters.empty() && p.starts_with(w.root);
        auto logits=planned?native::router(x,w.at(p+"gate.weight")):w.linear(p+"gate",x,nullopt,verifying);
        if(n<=4 && p.starts_with(w.root)){
            if(decode_window(n)) return native::experts(w,p,x,logits);
            auto [idx,scores]=verify::route(logits);
            return verify::window(w,p,x,idx,scores,verifying && n>=2);
        }
        auto scores=mx::softmax(logits,-1,true);
        auto idx=mx::slice(mx::argpartition(scores,248,1),{0,248},{n,256});
        scores=mx::take_along_axis(scores,idx,1);
        scores=scores/mx::sum(scores,1,true);
        auto routed=w.routed(p+"switch_mlp.",x,idx,scores);
        auto name=p+"shared_expert.";
        auto gated=[&]{
            if(offload && n>=32){
                auto pair=mx::split(accelerator->project_shared(w,x,routed),2,1);
                return silu(pair[0])*pair[1];
            }
            return silu(w.linear(name+"gate_proj",x))*w.linear(name+"up_proj",x);
        };
        auto shared=w.linear(name+"down_proj",gated());
        return routed+mx::sigmoid(w.linear(p+"shared_expert_gate",x))*shared;
    }
    // Restore every state at the accepted prefix, including the PLE convolution.
    void settle(const vector<int>& input,int keep,int first,int second){
        int n=int(input.size());
        if(keep<n){
            offset-=n-keep;
            prev=first;
            older=second;
            for(int i=0;i<keep;i++){older=input[i]==248044?248044:prev;prev=input[i];}
            size_t window=0,layer=0;
            for(int i=0;i<40;i++){
                auto& c=layers[i];
                if(i==1) ple_state=mx::contiguous(rows(windows.at(window++),keep,keep+9));
                if(i%4==3){
                    // KV and QSA use the accepted offset. The next write replaces rejected rows.
                    continue;
                }else{
                    c.conv=mx::contiguous(rows(windows.at(window++),keep,keep+3));
                    c.state=history.at(layer++).at(keep-1);
                }
            }
        }
        history.clear();
        windows.clear();
        verifying=false;
    }
    A predict(const A& h,const string& prefix) const {
        return w.linear("language_model.lm_head",mix(prefix+"hyper_connection_mixer.",h,false).first,nullopt,verifying);
    }
    A draft_attention(const string& p,const A& x,Cache& cache,int start){
        auto gated=attend_projected(p,native::draft_project(w,p+"q_proj",x),
            native::draft_project(w,p+"k_proj",x),native::draft_project(w,p+"v_proj",x),
            native::draft_project(w,p+"indexer.index_qk_proj",x),cache,start,A(start));
        return native::draft_project(w,p+"o_proj",gated);
    }
    A draft(const vector<int>& next,const A& hidden,Cache& cache,int start){
        bool offload=accelerator && (!accelerator->prompt_only || start<prompt_length);
        bool planned=!vision && w.adapters.empty() && next.size()<=4 && start+int(next.size())>=prompt_length;
        A ids(next.begin(),{int(next.size())},mx::int32);
        auto h=[&]{
            auto format=w.formats.find(w.root+"embed_tokens");
            bool packed=!vision && format!=w.formats.end() && format->second==pair{64,8};
            if(packed){
                for(int id:next) if(id<0 || id>=248320) throw invalid_argument("Invalid draft token");
                if(planned && !offload) return native::draft_input(w,hidden,ids);
            }
            auto input=norm("mtp.pre_fc_norm_embedding",packed?native::token_streams<1>(w,ids):w.embed(ids));
            auto emb=offload?accelerator->run(input,accelerator->usage,start<prompt_length)
                            :w.linear(DraftProjection::name,input);
            auto streams=mx::reshape(norm("mtp.pre_fc_norm_hidden",hidden),{-1,4,2048});
            return mx::reshape(mx::expand_dims(emb,1)+w.linear("mtp.fc_hidden",streams),{-1,8192});
        }();
        string p="mtp.layers.0.";
        auto mixer=[&](const string& name,const A& input){
            return planned?native::draft_mix(w,name,input,true):mix(name,input);
        };
        auto [x,scale]=mixer(p+"attn_hyper_connection.",h);
        int target=offset;
        offset=start;
        auto branch=planned?draft_attention(p+"self_attn.",x,cache,start):attention(p+"self_attn.",x,cache);
        offset=target;
        h=planned?native::residual(h,branch,scale):write(h,branch,scale);
        auto [in,gate]=mixer(p+"mlp_hyper_connection.",h);
        auto out=planned && !(shared_expert && offload)?
            native::experts<4>(w,p+"mlp.",in,native::draft_router(in,w.at(p+"mlp.gate.weight"))):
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
            windows.push_back(mx::concatenate(checkpoints,0));
            auto states=mx::split(*cache.state,h.shape(0),0);
            history.emplace_back(states.begin(),states.end()-1);
            cache.state=states.back();
        };
        auto attend=[&]{
            auto [x,scale]=mix(p+"attn_hyper_connection.",h);
            auto branch=linear?recurrent(p+"linear_attn.",x,cache,checkpoints):
                               attention(p+"self_attn.",x,cache);
            h=combine(branch,scale);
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
        if(!vision) for(int id:ids)
            if(id<0 || id>=248320) throw invalid_argument("Invalid embedding ID");
        A tokens(ids.begin(),{n},mx::int32);
        auto& plan=plans[decode_window(n)?n-1:0];
        vector<A> inputs;
        vector<optional<A>*> slots;
        int capacity=layers[3].keys?layers[3].keys->shape(2):0;
        bool record=decode_window(n) && !vision && w.adapters.empty() &&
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
        auto streams=[&]{
            auto format=w.formats.find(w.root+"embed_tokens");
            if(!vision && format!=w.formats.end() && format->second==pair(64,8)){
                return native::token_streams(w,tokens);
            }
            auto embeddings=w.embed(tokens);
            if(vision) embeddings=vision->embed(embeddings,offset);
            return mx::tile(embeddings,vector<int>{1,4});
        };
        auto h=streams();
        for(int i=0;i<40;i++){
            auto p=w.root+"layers."+to_string(i)+".";
            if(i==1){
                if(pending.valid()) mx::async_eval({h});
                auto emb=record?inputs[2]:prepare_ple(pending.valid()?pending.get():w.read_rows(ids,prev,older));
                h=ple(p+"ple.",h,emb);
            }
            h=layer(p,i,h);
            if(n<=4) fused++;
            if(!record && n>1 && i%4==3) mx::async_eval({h});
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
