#pragma once
#include "proposals.h"
#include "affine_rows.h"

struct FlashWeights {
    unordered_map<string,A> data;
    const bool dmtp;
    struct Projection {
        shared_ptr<ane::AneLinearModel> program;
        float limit=0;
    };
    mutable array<array<Projection,2>,2> programs;

    explicit FlashWeights(const string& path,bool dmtp):dmtp(dmtp){
        string model=dmtp?"DMTP":"DFlash2";
        if(!filesystem::is_regular_file(path)) throw invalid_argument("Missing "+model+" draft checkpoint at "+path);
        safetensors::Reader file(path);
        size_t elements=0;
        for(auto& t:file.tensors) elements+=t.bytes/2;
        if(elements!=(dmtp?358857216:395158784)) throw invalid_argument("Expected the Qwen4 35B "+model+" checkpoint");
        MemoryBudget::current().check(model.c_str(),file.size);
        for(auto& t:file.tensors){
            if(t.dtype!=gbr::bfloat16) throw invalid_argument(model+" requires BF16 weights");
            auto weight=file.read(t,true);
            if(dmtp && (t.name.ends_with("hc_norm.weight") || t.name=="hidden_norm.weight")){
                auto src=weight.data<_Float16>();
                vector<float> shifted(weight.size());
                auto count=weight.size();
                auto read_norm=[&](unsigned i){return float(src[i]);};
                auto store_norm=[&](unsigned i,double value){shifted[i]=float(value);};
#include "rattle/prepare_norm.inc"
                weight=A(shifted.begin(),weight.shape(),gbr::float32);
            }
            data.emplace(t.name,std::move(weight));
        }
        int dim=dmtp?256:128;
        vector<_Float16> kv,scale;
        for(int i=0;i<5;i++){
            auto p="layers."+to_string(i)+".self_attn.";
            for(auto key:{"k_proj.weight","v_proj.weight"}){
                auto& w=tensor(p+key,{dim*2,2048});
                auto src=w.data<_Float16>();
                kv.insert(kv.end(),src,src+w.size());
                data.erase(p+key);
            }
            auto gamma=tensor(p+"k_norm.weight",{dim}).data<_Float16>();
            scale.insert(scale.end(),gamma,gamma+dim);
        }
        data.emplace("context_kv",A(kv.begin(),{dim*20,2048},gbr::float16));
        data.emplace("context_scale",A(scale.begin(),{dim*5},gbr::float16));
    }
    const A& tensor(const string& key,gbr::Shape shape) const {
        auto it=data.find(key);
        if(it==data.end() || it->second.shape()!=shape) throw invalid_argument("Invalid draft tensor "+key);
        return it->second;
    }
};

// Only confirmed target rows enter history. Local proposal keys die with the block.
struct FlashDraft {
    const FlashWeights& weights;
    DraftProjection* accelerator;
    optional<A> history,full,pending;
    int offset=0;
    explicit FlashDraft(const FlashWeights& weights,DraftProjection* accelerator):
        weights(weights),accelerator(accelerator){}

    static A dispatch(gbr::Shape shape,native::Dispatch step,vector<A> inputs,gbr::Dtype type=gbr::float16){
        auto plan=make_shared<native::Plan>(vector<native::Dispatch>{std::move(step)},initializer_list<size_t>{});
        return A(shape,type,plan,std::move(inputs));
    }
    A project(const string& key,const A& x,int out) const {
        return native::dense_projection(x,weights.tensor(key+".weight",{out,x.shape(1)}));
    }
    A normalize(const A& x,const string& name) const {
        return native::draft_norm(x,fp32(weights.tensor(name+".weight",{2048})));
    }
    A rotate(const A& x,const A& gamma,int start,int heads) const {
        auto step=weights.dmtp?native::program::dmtp_rope(heads,x.shape(0)):native::program::flash_rope(heads,x.shape(0));
        return dispatch(x.shape(),std::move(step),{x,gamma,A({start,heads})});
    }
    A context(const A& x,bool kv,bool prompt){
        auto& w=kv?weights.tensor("context_kv",{weights.dmtp?5120:2560,2048}):weights.tensor("fc.weight",{2048,10240});
        if(!accelerator || (!prompt && accelerator->prompt_only)) return native::dense_projection(x,w);
        int n=x.shape(0),width=x.shape(1);
        bool small=n<=DraftProjection::short_tile;
        int tile=small?DraftProjection::short_tile:512;
        auto& [model,limit]=weights.programs[kv][small];
        if(!model){
            if(!ane::ane_fw_events_available()) throw runtime_error("DFlash2 requires ANE shared events");
            size_t count=w.size();
            auto raw=w.data<_Float16>();
            auto weight_at=[&](unsigned i){return float(raw[i]);};
            auto set_limit=[&](double value){limit=float(value);};
#include "rattle/ane_limit.inc"
            model=ane::ane_compile_fp16_linear({raw,count},width,tile);
        }
        auto result=model->project_shared(x,native::ane_scale(x,limit),x);
        auto& usage=accelerator->usage;
        int calls=(n+tile-1)/tile;
        usage.calls+=calls;
        usage.flash_calls+=calls;
        (prompt?usage.prompt:usage.decode)+=n;
        usage.flash_bytes+=int64_t(calls)*tile*(width+w.shape(0))*2;
        usage.flash_payload+=int64_t(n)*(width+w.shape(0))*2;
        return result;
    }
    A capture(const vector<A>& taps,int count,bool prompt){
        int n=weights.dmtp?count:min(count,2047);
        vector<A> sources;
        for(int i=0;i<5;i++){
            const auto& h=taps.at(i);
            if(h.shape(1)!=2048 || h.shape(0)<count) throw runtime_error("DFlash2 capture shape");
            sources.push_back(fp16(rows(h,count-n,count)));
        }
        auto x=dispatch({n,10240},native::program::flash_capture(n),std::move(sources));
        return context(x,false,prompt);
    }
    void prepare(const vector<A>& taps){
        pending=capture(taps,taps.front().shape(0),true);
        if(!accelerator) gbr::async_eval({*pending});
    }
    void commit(const vector<A>& taps,int count,bool prompt){
        auto fc=prompt?std::move(pending.value()):capture(taps,count,false);
        pending.reset();
        auto ctx=normalize(fc,"hidden_norm");
        auto kv=context(ctx,true,prompt);
        int n=kv.shape(0);
        if(weights.dmtp){
            auto fresh=rotate(kv,weights.tensor("context_scale",{1280}),offset,10);
            auto append=[&](optional<A>& cache,int width,int limit){
                int added=min(n,limit),keep=min(offset,limit-added);
                auto old=keep?rows(*cache,cache->shape(0)-keep,cache->shape(0)):fresh;
                cache=dispatch({keep+added,width},native::program::dmtp_history(keep+added,width),
                               {old,fresh,A({keep,width,n-added,0})});
            };
            append(history,4096,2047);
            append(full,1024,offset+n);
            offset+=count;
            gbr::async_eval({*history,*full});
            return;
        }
        auto fresh=rotate(kv,weights.tensor("context_scale",{640}),offset+count-n,10);
        int retained=min(offset,2047-n);
        if(retained){
            auto old=rows(*history,history->shape(0)-retained,history->shape(0));
            history=dispatch({retained+n,2560},native::program::flash_history(retained+n),{old,fresh,A(retained)});
        }else history=fresh;
        offset+=count;
        gbr::async_eval({*history});
    }
    void check_programs() const {
        if(accelerator) for(auto& group:weights.programs) for(auto& projection:group){
            if(projection.program && projection.program->has_error()) throw runtime_error("DFlash2 ANE projection failed");
        }
    }
    void finish() const {
        if(full) gbr::eval(vector<A>{*history,*full});
        else if(history) gbr::eval(*history);
        check_programs();
    }
    A attention(int i,const string& p,const A& x) const {
        if(weights.dmtp){
            auto q=rotate(project(p+"q_proj",x,4096),weights.tensor(p+"q_norm.weight",{256}),offset,16);
            auto w=rows(weights.tensor("context_kv",{5120,2048}),i*1024,(i+1)*1024);
            auto local=rotate(native::dense_projection(x,w),weights.tensor(p+"k_norm.weight",{256}),offset,2);
            const auto& past=i==4?*full:*history;
            auto out=dispatch(q.shape(),native::program::dmtp_attention(q.shape(0)),{q,past,local,A({past.shape(0),i})});
            auto gate=project(p+"output_gate_proj",x,4096);
            return project(p+"o_proj",dispatch(q.shape(),native::program::dmtp_gate(),{out,gate}),2048);
        }
        auto q=rotate(project(p+"q_proj",x,2048),weights.tensor(p+"q_norm.weight",{128}),offset,16);
        auto w=rows(weights.tensor("context_kv",{2560,2048}),i*512,(i+1)*512);
        auto local=rotate(native::dense_projection(x,w),weights.tensor(p+"k_norm.weight",{128}),offset,2);
        auto out=dispatch(x.shape(),native::program::flash_attention(x.shape(0)),
                          {q,*history,local,A({history->shape(0),i})});
        return project(p+"o_proj",out,2048);
    }
    pair<A,A> mix(const A& h,const string& p,bool inject) const {
        auto streams=hc::grouped_norm(h,weights.tensor(p+"hc_norm.weight",{8192}));
        auto x=gbr::reshape(streams,h.shape());
        auto low=hc::activate(project(p+"input_mix_weight_down",x,256));
        auto up=project(p+"input_mix_weight_up",low,8192);
        if(!inject) return {hc::final_mix(x,up),x};
        return hc::combine(x,up,project(p+"block_inject_weight",x,4));
    }
    A block(const A& x,int i,bool mlp) const {
        string p="layers."+to_string(i)+".",conv=p+(mlp?"mlp_conv.":"attention_conv.");
        const auto& base=weights.tensor(conv+"base_kernel",{2,2,2048});
        optional<A> scale;
        auto mixed=[&]{
            if(!weights.dmtp) return normalize(x,p+(mlp?"post_attention_layernorm":"input_layernorm"));
            auto hc=mix(x,p+(mlp?"mlp_hc.":"attn_hc."),true);
            scale=hc.second;
            return hc.first;
        };
        auto y=mixed();
        auto dyn=project(conv+"kernel_projection",y,512);
        auto apply=[&](int side){
            if(weights.dmtp) return dispatch(y.shape(),native::program::dmtp_conv(y.shape(0)),
                                             {y,base,dyn,A({side,int(mlp)})});
            return dispatch(x.shape(),native::program::flash_conv(x.shape(0)),{y,base,dyn,x,A(side)},gbr::float32);
        };
        y=fp16(apply(0));
        if(mlp){
            int width=weights.dmtp?512:6144;
            auto gate=project(p+"mlp.gate_proj",y,width);
            auto up=project(p+"mlp.up_proj",y,width);
            gbr::Shape shape{y.shape(0)*(width/512),512};
            auto activated=native::expert_swiglu(gbr::reshape(gate,shape),gbr::reshape(up,shape));
            y=project(p+"mlp.down_proj",gbr::reshape(activated,gate.shape()),2048);
        }else y=attention(i,p+"self_attn.",y);
        auto output=apply(1);
        return scale?native::residual(x,output,*scale):output;
    }
    A select(const Weights& target,DraftHead& head,const A& x,int anchor) const {
        using namespace native;
        if(head.prefix!=head.requested || head.recent.size()>=head.refresh) head.build_selection(head.requested);
        int count=x.shape(0),total=head.prefix+int(head.extra.size()),tiles=(head.distinct+4095)/4096;
        auto edge=project("candidate_selector.hidden_projection",x,256);
        vector<A> args{x};
        target.bind_affine(args,{target.head});
        args.insert(args.end(),{*head.selection,A(head.distinct),edge,
            weights.tensor("candidate_selector.predecessor_codebook",{248320,256}),
            weights.tensor("candidate_selector.successor_codebook",{248320,256}),A({anchor,count})});
        static Library lib(rattle::msl::affine_rows(false,"",false,false,true,rattle::msl::projection_math,
            rattle::model::hidden,rattle::model::vocabulary,rattle::model::head_group,rattle::model::head_bits,
            rattle::model::draft_tile,rattle::model::draft_columns,native::unbounded_rows));
        static auto project_head=lib.pipeline(rattle::msl::entry::affine_rows);
        vector<Dispatch> steps{
            program::flash_project(project_head,total,count),
            program::flash_local(tiles,count),program::flash_merge(count),program::flash_select()
        };
        size_t slots=size_t(count)*tiles*16;
        vector<size_t> offsets;
        auto bytes=Workspace::layout(0,SIZE_MAX,{size_t(count)*248320*2,slots*2,slots*4,size_t(count)*16*4},
                                     [&](size_t start){offsets.push_back(start);});
        auto plan=make_shared<Plan>(std::move(steps),std::move(offsets),bytes,true);
        return A({count},gbr::int32,plan,std::move(args));
    }
    void continue_mtp(const Weights& target,DraftHead& head,vector<int>& input,int count,const A& prediction) const {
        optional<A> x;
        auto seed=[&](int mask,int slots){
            vector<int> ids=input;
            while(int(ids.size())<slots) ids.push_back(mask++);
            auto tokens=native::token_streams<1>(target,A(ids.begin(),{slots},gbr::int32));
            auto norm=normalize(prediction,"mtp_prefix_conditioner.norm");
            auto low=project("mtp_prefix_conditioner.down_proj",norm,256);
            auto delta=project("mtp_prefix_conditioner.proj",low,2048);
            x=dispatch({slots,8192},native::program::dmtp_input(),{tokens,delta});
        };
        auto mix_attention=[&](int i){x=block(*x,i,false);};
        auto mix_mlp=[&](int i){x=block(*x,i,true);};
        auto select_tail=[&](int first,int end){
            auto mixed=mix(rows(*x,first,end),"hc_mixer.",false).first;
            auto choice=select(target,head,mixed,input[1]);
            gbr::eval(choice);
            for(int i=0;i<end-first;i++){
                int id=choice.data<int>()[i];
                input.push_back(id);
                if(id==248046 || id==248044) break;
            }
        };
#include "rattle/dmtp_block.inc"
    }
    void propose(const Weights& target,DraftHead& head,vector<int>& input,int count) const {
        vector<int> ids(count+1,248077);
        ids[0]=input.front();
        auto x=fp32(native::token_streams<1>(target,A(ids.begin(),{count+1},gbr::int32)));
        for(int i=0;i<5;i++){
            x=block(x,i,false);
            x=block(x,i,true);
        }
        auto choice=select(target,head,normalize(rows(x,1,count+1),"norm"),input.front());
        gbr::eval(choice);
        check_programs();
        for(int i=0;i<count;i++){
            int id=choice.data<int>()[i];
            input.push_back(id);
            if(id==248046 || id==248044) break;
        }
    }
};
