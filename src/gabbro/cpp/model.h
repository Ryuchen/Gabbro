#pragma once
#include "ane.h"
#include "gdn.h"
#include "hc.h"
#include "qsa.h"
#include "verify.h"
#include "graph.h"
#include "vision.h"

struct Cache {
    optional<A> conv, state, keys, values, index;
    static A append(optional<A>& slot,const A& x,int axis){
        slot=slot?mx::concatenate({*slot,x},axis):x;
        return *slot;
    }
    static A extend(optional<A>& slot,const A& x,int axis,int offset,bool reserve){
        if(!slot || (!reserve && slot->shape(axis)==offset)) return append(slot,x,axis);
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
    verify::Resident residents[40];
    unique_ptr<replay::Graph> graphs[40][GABBRO_TRIAL>=10?16:4];
    int captures=0,replays=0,fused=0,hot_hits=0,overlaps=0;

    optional<A> ple_state;
    DraftProjection* accelerator=nullptr;
    bool shared_expert=false;
    int prompt_length=0,radix_rows=0;
    Cache draft_cache;
    int draft_offset=0;
    bool verifying=false;
    vector<vector<A>> history,carry;
    vector<A> windows;
    int offset=0,prev=248044,older=248044;
    explicit Session(const Weights& weights):w(weights){}

    A norm(const string& p,const A& x) const {
        return fp16(mx::fast::rms_norm(x,w.prepared.at(p+".weight"),1e-6));
    }
    A grouped(const string& p,const A& x) const {
        auto scale=mx::reshape(w.prepared.at(p+".weight"),{4,2048});
#ifdef M1_KERNELS
        if(m1max() && x.dtype()==mx::float16) return hc::grouped_norm(x,scale);
#endif
        auto groups=mx::reshape(fp32(x),{-1,4,2048});
        return fp16(mx::fast::rms_norm(groups,nullopt,1e-6)*scale);
    }
    pair<A,A> mix(const string& p,const A& h,bool inject=true) const {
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
    A ple(const string& p,const A& h,Weights::Packed packed){
        prev=packed.prev;older=packed.older;hot_hits+=packed.hits;
        auto emb=w.unpack(packed);

        auto keys=grouped(p+"norm_key",w.linear(p+"key_proj",emb,nullopt,verifying));
        auto q=grouped(p+"norm_query",h);
        auto gate=mx::sum(keys*q,-1,true)*halfval(1.f/sqrtf(2048));
        gate=mx::sign(gate)*mx::sqrt(mx::maximum(mx::abs(gate),halfval(1e-6)));
        auto val=mx::expand_dims(w.linear(p+"value_proj",emb,nullopt,verifying),1);
        auto gated=mx::reshape(mx::sigmoid(gate)*val,h.shape());
        auto x=mx::reshape(grouped(p+"norm_conv",gated),h.shape());
        return h+(gated+convolution(p,x,ple_state,3));
    }
    A recurrent(const string& p,const A& x,Cache& cache){
        auto qkv=w.linear(p+"in_proj_qkv",x,nullopt,verifying);
        auto previous=cache.conv?*cache.conv:mx::zeros({3,8192},mx::float16);
        if(verifying) windows.push_back(mx::concatenate({previous,qkv},0));
        auto parts=gdn_inputs(qkv,previous,w.at(p+"conv1d.weight"));
        auto q=parts[0],k=parts[1],v=parts[2];
        cache.conv=parts[3];
        auto a=w.linear(p+"in_proj_a",x)+w.at(p+"dt_bias");
        auto decay=mx::exp(w.prepared.at(p+"A_log")*mx::logaddexp(a,halfval(0)));
        auto beta=mx::sigmoid(w.linear(p+"in_proj_b",x));
        if(!cache.state) cache.state=mx::zeros({1,32,128,128},mx::float32);
        auto verify_fn=&gdn_verify;
#ifdef M1_KERNELS
        if(verifying && m1max() && q.shape(1)>=2 && q.shape(1)<=4 && gdn_steps_compatible())
            verify_fn=GABBRO_TRIAL>=2?gdn_window<true>:gdn_steps;
#endif
        auto prior=carry.empty()?nullptr:&carry.at(history.size());
        auto result=prior?gdn_transition<true>(q,k,v,decay,beta,prior->at(0),history.emplace_back(),prior):
            verifying?verify_fn(q,k,v,decay,beta,*cache.state,history.emplace_back()):
            mx::fast::gated_delta_update(q,k,v,mx::expand_dims(decay,0),mx::expand_dims(beta,0),cache.state);
        cache.state=result[1];
        auto& y=result[0];
        auto z=w.linear(p+"in_proj_z",x,nullopt,verifying);
        return w.linear(p+"out_proj",gdn_output(y,z,w.at(p+"norm.weight")),nullopt,verifying);
    }
    A heads(const A& x,int count,int width) const {
        return mx::transpose(mx::reshape(x,{1,-1,count,width}),{0,2,1,3});
    }
    A rotate(const A& x,int offset) const {
        if(vision) return vision->rotate(x,offset);
        return mx::fast::rope(x,64,false,1e7f,1.f,offset);
    }
    optional<A> selection(const string& p,const A& x,Cache& cache,int offset,bool reserve){
        int n=x.shape(0),len=offset+n,blocks=len/4;
        auto proj=mx::split(w.linear(p+"index_qk_proj",x),mx::Shape{512},1);
        auto raw=Cache::extend(cache.index,proj[1],0,offset,reserve);
        if(blocks<=512) return nullopt;
        auto q=rotate(norm(p+"q_layernorm",heads(proj[0],4,128)),offset);
        auto pool=mx::mean(fp32(mx::reshape(rows(raw,0,blocks*4),{blocks,4,128})),1);
        auto keys=norm(p+"k_layernorm",fp16(pool));
        // Block positions are 0, 4, 8, ... in the uncompressed sequence.
        keys=mx::reshape(keys,{1,1,blocks,128});
        keys=vision?vision->rotate(keys,0,4):mx::fast::rope(keys,64,false,1e7f,4.f,0);
        auto score=mx::matmul(fp32(q),mx::swapaxes(fp32(keys),2,3));
        score=mx::reshape(mx::sum(mx::maximum(score,A(0.f)),1),{n,blocks})/A(sqrtf(128));
#ifdef M1_KERNELS
        if(m1max() && offset>=16384 && n>=16){
            radix_rows+=n;
            auto top=qsa_top_blocks(score,offset);
            return mx::contiguous(mx::reshape(top,{1,1,n,512}));
        }
#endif
        auto ends=mx::reshape(mx::arange(offset+1,len+1),{n,1});
        auto complete=mx::floor_divide(ends,A(4));
        score=mx::where(mx::arange(blocks)<complete,score,A(-INFINITY));
        auto top=mx::slice(mx::argpartition(score,blocks-512,1),{0,blocks-512},{n,blocks});
#ifdef M1_KERNELS
        // At 16K the two- and three-row windows are faster with the MLX mask.
        if(m1max() && n<=4 && (offset<16384 || n==1 || n==4))
            return qsa_decode_mask(top,offset);
        if(m1max() && offset>=2048 && n>=16)
            return mx::contiguous(mx::reshape(top,{1,1,n,512}));
#endif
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
        auto parts=mx::split(mx::reshape(w.linear(p+"q_proj",x,nullopt,verifying),{-1,16,512}),2,2);
        auto q=rotate(norm(p+"q_norm",heads(parts[0],16,256)),offset);
        auto k=rotate(norm(p+"k_norm",heads(w.linear(p+"k_proj",x),2,256)),offset);
        auto v=heads(w.linear(p+"v_proj",x),2,256);
        bool reserve=false;
#ifdef M1_KERNELS
        reserve=verifying && offset>=16384 && m1max();
#endif
        k=Cache::extend(cache.keys,k,2,offset,reserve);
        v=Cache::extend(cache.values,v,2,offset,reserve);
        auto mask=selection(p+"indexer.",x,cache,offset,reserve);
        auto y=
#ifdef M1_KERNELS
            mask && mask->dtype()==mx::uint32 ?
                omlx::attention::sparse_gqa_attention(q,k,v,*mask,1.f/16,offset,72,64):
#endif
            mx::fast::scaled_dot_product_attention(q,k,v,1.f/16,-1,mask?"":"causal",mask);
        y=mx::reshape(mx::swapaxes(y,1,2),{-1,4096});
        return w.linear(p+"o_proj",y*mx::sigmoid(mx::reshape(parts[1],y.shape())),nullopt,verifying);
    }
    A moe(const string& p,const A& x,bool offload=false,verify::Resident* resident=nullptr) const {
        int n=x.shape(0);
        auto scores=mx::softmax(w.linear(p+"gate",x,nullopt,verifying),-1,true);
        if(resident && resident->buffers.empty()){
            auto id=mx::reshape(mx::argmax(mx::sum(scores,0)),{1});
            resident->prepare(w,p,id);
        }
        auto idx=mx::slice(mx::argpartition(scores,248,1),{0,248},{n,256});
        scores=mx::take_along_axis(scores,idx,1);
        scores=scores/mx::sum(scores,1,true);
        if(n<=4 && p.starts_with(w.root)){
            bool share=false;
#ifdef M1_KERNELS
            share=verifying && n>=2 && m1max();
#endif
            return verify::window(w,p,x,idx,scores,share,resident);
        }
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
    // The correction token belongs to the output, not the evaluated prefix.
    static A accepted_prefix(const A& predictions,const vector<int>& input){
        static auto run=mx::fast::metal_kernel("m1_accept",
            {"predictions","draft"},{"decision"},draft_prefix+R"metal(
            decision[0]=keep;
        )metal");
        int n=int(input.size());
        return run({predictions,A(input.begin(),{n},mx::uint32)},{{1}},{mx::uint32},
                   {1,1,1},{1,1,1},{{"STEPS",n}},nullopt,false,{})[0];
    }
    int verify_gpu(const A& predictions,const vector<int>& input){
        int n=int(input.size());
        if constexpr(GABBRO_TRIAL<6) return commit_gpu(accepted_prefix(predictions,input),n);
        auto first=gdn_verify_commit(history.at(0),windows.at(0),predictions,
                                     A(input.begin(),{n},mx::uint32));
        int keep=0;
        if constexpr(GABBRO_TRIAL>=7){
            mx::async_eval(first);
        }else{
            mx::eval(first);
            keep=int(first[2].item<uint32_t>());
            if(keep==n) return keep;
        }
        // Uncommitted outputs must never replace the forward state on a full match.
        vector<A> work;
        work.reserve(58);
        for(size_t layer=1;layer<history.size();layer++){
            auto pair=gdn_restore_commit(history.at(layer),windows.at(layer+1),first[2]);
            work.insert(work.end(),pair.begin(),pair.end());
        }
        if constexpr(GABBRO_TRIAL>=7){
            mx::async_eval(work);
            keep=int(first[2].item<uint32_t>());
            if(keep==n) return keep;
        }
        layers[0].state=first[0];
        layers[0].conv=first[1];
        // PLE precedes the second recurrent layer in the verification trace.
        ple_state=rows(windows.at(1),keep,keep+9);
        size_t slot=0;
        for(int i=1;i<40;i++)if(i%4!=3){
            layers[i].state=work.at(slot++);
            layers[i].conv=work.at(slot++);
        }
        if constexpr(GABBRO_TRIAL<7){
            work.push_back(*ple_state);
            mx::eval(work);
        }
        return keep;
    }
    int commit_gpu(const A& decision,int steps){
        if constexpr(GABBRO_TRIAL>=5){
            mx::eval(decision);
            // The forward pass already owns the exact state at the end of the window.
            if(int(decision.item<uint32_t>())==steps) return steps;
        }
        vector<A> work{decision};
        auto indices=mx::arange(3)+mx::astype(decision,mx::int32);
        auto ple_indices=mx::arange(9)+mx::astype(decision,mx::int32);
        size_t window=0,layer=0;
        for(int i=0;i<40;i++){
            if(i==1){
                ple_state=mx::take(windows.at(window++),ple_indices,0);
                work.push_back(*ple_state);
            }
            if(i%4==3) continue;
            auto& cache=layers[i];
            cache.conv=mx::take(windows.at(window++),indices,0);
            cache.state=gdn_commit(history.at(layer++),decision);
            work.insert(work.end(),{*cache.state,*cache.conv});
        }
        mx::eval(work);
        return int(decision.item<uint32_t>());
    }
    // Restore every state at the accepted prefix, including the PLE convolution.
    void settle(const vector<int>& input,int keep,int first,int second,bool device=false){
        int n=int(input.size());
        if(keep<n){
            offset-=n-keep;
            prev=first;
            older=second;
            for(int i=0;i<keep;i++){older=input[i]==248044?248044:prev;prev=input[i];}
        }
        if(keep<n && !device){
            size_t window=0,layer=0;
            for(int i=0;i<40;i++){
                auto& c=layers[i];
                if(i==1) ple_state=mx::contiguous(rows(windows.at(window++),keep,keep+9));
                if(i%4==3){
                    // KV and QSA use the accepted offset. The next write replaces rejected rows.
                    continue;
                }else{
                    c.conv=mx::contiguous(rows(windows.at(window++),keep,keep+3));
                    const auto& saved=history.at(layer++);
                    c.state=saved.back().ndim()==1?gdn_replay(saved,keep):saved.at(keep-1);
                }
            }
        }
        // Bound the replay chain to two windows, including full-accept runs.
        if(GABBRO_TRIAL>=10 && device && keep==n && carry.empty()) carry.swap(history);
        else carry.clear();
        history.clear();
        windows.clear();
        verifying=false;
    }
    A predict(const A& h,const string& prefix) const {
        return w.linear("language_model.lm_head",mix(prefix+"hyper_connection_mixer.",h,false).first,nullopt,verifying);
    }
    A draft(const vector<int>& next,const A& hidden,Cache& cache,int start){
        auto input=norm("mtp.pre_fc_norm_embedding",w.embed(next));
        bool offload=accelerator && (!accelerator->prompt_only || start<prompt_length);
        auto emb=offload?accelerator->run(input,accelerator->usage,start<prompt_length)
                            :w.linear(DraftProjection::name,input);
        auto streams=mx::reshape(norm("mtp.pre_fc_norm_hidden",hidden),{-1,4,2048});
        auto h=mx::reshape(mx::expand_dims(emb,1)+w.linear("mtp.fc_hidden",streams),{-1,8192});
        string p="mtp.layers.0.";
        auto [x,scale]=mix(p+"attn_hyper_connection.",h);
        int target=offset;
        offset=start;
        auto branch=attention(p+"self_attn.",x,cache);
        offset=target;
        h=write(h,branch,scale);
        auto [in,gate]=mix(p+"mlp_hyper_connection.",h);
        return write(h,moe(p+"mlp.",in,shared_expert && offload),gate);
    }
    // Attention positions and PLE depend on this invocation. Only trace the
    // fixed-shape portion of a layer. State and rollback windows are outputs.
    A layer(const string& p,int i,A h){
        auto& cache=layers[i];
        bool linear=i%4!=3;
        auto attend=[&]{
            auto [x,scale]=mix(p+"attn_hyper_connection.",h);
            auto branch=linear?recurrent(p+"linear_attn.",x,cache):
                               attention(p+"self_attn.",x,cache);
            h=write(h,branch,scale);
        };
        if(!linear) attend();
        int n=h.shape(0);
        bool trace=n<=4 && offset>0 && (n==1 || verifying);
        verify::Resident* resident=nullptr;
#ifdef M1_KERNELS
        if(GABBRO_TRIAL>=12 && verifying && n>=2 && n<=4 && m1max()){
            resident=&residents[i];
            // Capture only after the request-local buffers have become constants.
            if(resident->buffers.empty()) trace=false;
        }
#endif
        auto prior=linear && !carry.empty()?&carry.at(history.size()):nullptr;
        int variant=prior?4*(prior->at(1).shape(1)-1):0;
        auto& program=graphs[i][trace?variant+n-1:0];
        vector<A> args;
        if(trace){
            args.push_back(h);
            if(linear){
                args.push_back(*cache.conv);
                if(prior) args.insert(args.end(),prior->begin(),prior->end());
                else args.push_back(*cache.state);
            }
            if(program){
                auto out=program->run(args);
                if(linear){
                    cache.conv=out[1];
                    cache.state=out[2];
                    if(verifying){
                        windows.push_back(out[3]);
                        history.emplace_back(out.begin()+4,out.end());
                    }
                }
                replays++;
                return out.front();
            }
        }
        if(linear) attend();
        auto [in,gate]=mix(p+"mlp_hyper_connection.",h);
        h=write(h,moe(p+"mlp.",in,false,resident),gate);
        if(trace){
            vector<A> out{h};
            if(linear){
                out.insert(out.end(),{*cache.conv,*cache.state});
                if(verifying){
                    out.push_back(windows.back());
                    out.insert(out.end(),history.back().begin(),history.back().end());
                }
            }
            program=make_unique<replay::Graph>(args,out);
            captures++;
        }
        return h;
    }
    A forward(const vector<int>& ids,bool verify=false){

        verifying=verify;
        if(!verify) carry.clear();

        future<Weights::Packed> pending;
        if(ids.size()>=32){
            pending=async(launch::async,[this,&ids,p=prev,o=older]{return w.read_rows(ids,p,o);});
            overlaps++;
        }
        auto embeddings=w.embed(ids);

        if(vision) embeddings=vision->embed(embeddings,offset);
        auto h=mx::tile(embeddings,vector<int>{1,4});
        for(int i=0;i<40;i++){
            auto p=w.root+"layers."+to_string(i)+".";
            if(i==1){
                if(pending.valid()) mx::async_eval({h});
                h=ple(p+"ple.",h,pending.valid()?pending.get():w.read_rows(ids,prev,older));
            }

            h=layer(p,i,h);
            if(ids.size()<=4) fused++;
            if(ids.size()>1 && i%4==3) mx::async_eval({h});
        }
        offset+=ids.size();
        return h;
    }
};
