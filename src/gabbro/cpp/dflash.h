#pragma once
#include "proposals.h"

struct FlashWeights {
    unordered_map<string,A> data;
    struct Projection {
        shared_ptr<ane::AneLinearModel> program;
        float limit=0;
    };
    mutable array<array<Projection,2>,2> programs;

    explicit FlashWeights(const string& path){
        if(!filesystem::is_regular_file(path)) throw invalid_argument("Install dflash2/model.safetensors beside the server binary");
        safetensors::Reader file(path);
        size_t elements=0;
        for(auto& t:file.tensors) elements+=t.bytes/2;
        if(elements!=395158784) throw invalid_argument("Expected the Qwen4 35B DFlash2 checkpoint");
        MemoryBudget::current().check("DFlash2",file.size);
        for(auto& t:file.tensors){
            if(t.dtype!=gbr::bfloat16) throw invalid_argument("DFlash2 requires BF16 weights");
            data.emplace(t.name,file.read(t,true));
        }
        vector<_Float16> kv,scale;
        for(int i=0;i<5;i++){
            auto p="layers."+to_string(i)+".self_attn.";
            for(auto key:{"k_proj.weight","v_proj.weight"}){
                auto& w=tensor(p+key,{256,2048});
                auto src=w.data<_Float16>();
                kv.insert(kv.end(),src,src+w.size());
                data.erase(p+key);
            }
            auto gamma=tensor(p+"k_norm.weight",{128}).data<_Float16>();
            scale.insert(scale.end(),gamma,gamma+128);
        }
        data.emplace("context_kv",A(kv.begin(),{2560,2048},gbr::float16));
        data.emplace("context_scale",A(scale.begin(),{640},gbr::float16));
    }
    const A& tensor(const string& key,gbr::Shape shape) const {
        auto it=data.find(key);
        if(it==data.end() || it->second.shape()!=shape) throw invalid_argument("Invalid DFlash2 tensor "+key);
        return it->second;
    }
};

// Only confirmed target rows enter history. Local proposal keys die with the block.
struct FlashDraft {
    const FlashWeights& weights;
    DraftProjection* accelerator;
    optional<A> history,pending;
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
        return dispatch(x.shape(),native::program::flash_rope(heads,x.shape(0)),{x,gamma,A({start,heads})});
    }
    A context(const A& x,bool kv,bool prompt){
        auto& w=kv?weights.tensor("context_kv",{2560,2048}):weights.tensor("fc.weight",{2048,10240});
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
        int n=min(count,2047);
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
        if(history) gbr::eval(*history);
        check_programs();
    }
    A attention(int i,const string& p,const A& x) const {
        auto q=rotate(project(p+"q_proj",x,2048),weights.tensor(p+"q_norm.weight",{128}),offset,16);
        auto w=rows(weights.tensor("context_kv",{2560,2048}),i*512,(i+1)*512);
        auto local=rotate(native::dense_projection(x,w),weights.tensor(p+"k_norm.weight",{128}),offset,2);
        auto out=dispatch(x.shape(),native::program::flash_attention(x.shape(0)),
                          {q,*history,local,A({history->shape(0),i})});
        return project(p+"o_proj",out,2048);
    }
    A block(const A& x,int i,bool mlp) const {
        string p="layers."+to_string(i)+".",conv=p+(mlp?"mlp_conv.":"attention_conv.");
        const auto& base=weights.tensor(conv+"base_kernel",{2,2,2048});
        auto y=normalize(x,p+(mlp?"post_attention_layernorm":"input_layernorm"));
        auto dyn=project(conv+"kernel_projection",y,512);
        auto apply=[&](int side){
            return dispatch(x.shape(),native::program::flash_conv(x.shape(0)),{y,base,dyn,x,A(side)},gbr::float32);
        };
        y=fp16(apply(0));
        if(mlp){
            auto gate=project(p+"mlp.gate_proj",y,6144);
            auto up=project(p+"mlp.up_proj",y,6144);
            gbr::Shape shape{y.shape(0)*12,512};
            auto activated=native::expert_swiglu(gbr::reshape(gate,shape),gbr::reshape(up,shape));
            y=project(p+"mlp.down_proj",gbr::reshape(activated,gate.shape()),2048);
        }else y=attention(i,p+"self_attn.",y);
        return apply(1);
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
            rattle::model::draft_tile,rattle::model::draft_columns));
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
