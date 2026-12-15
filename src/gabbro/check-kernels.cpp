#include "decode.h"
#include <random>
static int errors=0;
A rnd(mx::Shape shape,float scale=1.f){
    static mt19937 gen(49);
    uniform_real_distribution<float> d(-scale,scale);
    int size=1;
    for(int dim:shape) size*=dim;
    vector<float> data(size);
    for(auto& val:data) val=d(gen);
    return fp16(A(data.begin(),shape,mx::float32));
}
void check(string name,A a,A b){
    auto diff=mx::abs(fp32(a)-fp32(b));
    auto mismatch=mx::sum(mx::not_equal(a,b)).item<uint32_t>();
    cout<<name<<" "<<mismatch<<"/"<<a.size()<<" max="<<mx::max(diff).item<float>()<<endl;
    if(mismatch) errors++;
}
int main(int argc,char** argv){
    for(string prefix:{"language_model.model.","model.language_model.","language_model.","model.",""}){
        if(Weights::tensor_name(prefix+"mtp.fc_embedding.scales")!="mtp.fc_embedding.scales") return 1;
    }
    if(Weights::tensor_name("language_model.model.layers.1")!="language_model.model.layers.1") return 1;
    if constexpr(GABBRO_TRIAL>=8){
        auto expect=[](const vector<int>& prompt,const vector<int>& output,int limit,vector<int> expected){
            PromptLookup lookup(prompt);
            for(int id:output) lookup.append(id);
            vector<int> window{output.back()};
            int count=lookup.propose(window,limit);
            if(lookup.needs_confirmation!=(!expected.empty()) || count!=int(expected.size()) || vector<int>(window.begin()+1,window.end())!=expected)
                throw runtime_error("N-gram continuation mismatch");
        };
        expect({1,2,3,4,5,6,7},{1,2,3,4},2,{5,6});
        expect({},{1,2,3,4,5,6,7,1,2,3,4},3,{5,6,7});
        expect({1,2,3,4,5,9},{1,2,3,4,5,6,1,2,3,4},3,{5});
        expect({1,2,3,4,9},{1,2,3,4,5,6,1,2,3,4},3,{});
        expect({1,2,3,4,9},{8,1,2,3,4,5,6,8,1,2,3,4},3,{5,6,8});
        expect({1,2,3,4,248044},{1,2,3,4},3,{});
        expect({1,2,3,4,5},{1,2,3,4},0,{});
    }
    if constexpr(GABBRO_TRIAL>=11){
        auto close=DraftTree::roots(fp16(A({0.f,2.f,1.5f})));
        auto clear=DraftTree::roots(fp16(A({0.f,3.f,1.f})));
        DraftTree branch{2,9},reject{2,9},later{2,9};
        if(close!=pair{1,2} || clear!=pair{1,-1} || branch.follow({2})!=9 || branch.follow({2})!=-1 ||
           later.follow({1,2})!=-1 || reject.follow({1})!=-1 || reject.follow({2})!=-1)
            throw runtime_error("Invalid candidate tree");
    }
    bool cold=argc==2 && string(argv[1])=="--cold";
    if(argc!=1 && !cold && !(argc==3 && string(argv[1])=="--model")){
        cerr<<"Usage: check-kernels [--cold | --model PATH]\n";
        return 2;
    }
    // Start with a prompt, as the server does. MLX 0.32.5 can produce
    // different single-step rounding when a short update runs first.
    auto warm=mx::fast::gated_delta_update(
        rnd({1,53,16,128},.1),rnd({1,53,16,128},.1),rnd({1,53,32,128}),
        mx::sigmoid(fp32(rnd({1,53,32}))),mx::sigmoid(rnd({1,53,32})),
        mx::zeros({1,32,128,128},mx::float32));
    if(!cold) mx::eval(warm);
    bool fused=gdn_steps_compatible();
    cout<<"GDN fused "<<fused<<endl;
    if(!cold && !fused) return 1;
    for(int n:{2,3,4}){
        auto q=rnd({1,n,16,128},0.1),k=rnd({1,n,16,128},.1),v=rnd({1,n,32,128});
        auto decay=mx::sigmoid(fp32(rnd({n,32}))),beta=mx::sigmoid(rnd({n,32}));
        auto state=fp32(rnd({1,32,128,128}));
        vector<A> checkpoints;
        auto out=(fused?gdn_steps:gdn_verify)(q,k,v,decay,beta,state,checkpoints);
        vector<A> tape;
        auto compact=gdn_window<true>(q,k,v,decay,beta,state,tape);
        check("tape_y",compact[0],out[0]);
        if(lazy_gdn && (compact[1].status()!=A::Status::unscheduled ||
                        tape.back().size()!=size_t(n*32*129)))
            throw runtime_error("GDN materialized a speculative state");
        check("tape_final",compact[1],out[1]);
        if constexpr(GABBRO_TRIAL>=10){
            vector<A> joined,separate;
            auto next=gdn_transition<true>(q,k,v,decay,beta,state,joined,&tape);
            auto plain=gdn_window<true>(q,k,v,decay,beta,compact[1],separate);
            check("carry_y",next[0],plain[0]);
            for(int keep=1;keep<=n;keep++)
                check("carry_state",gdn_replay(joined,n+keep),gdn_replay(separate,keep));
        }
        vector<A> expected;
        for(int i=0;i<n;i++){
            auto row=[&](A t){auto end=t.shape();auto start=end;fill(start.begin(),start.end(),0);start[1]=i;end[1]=i+1;return mx::contiguous(mx::slice(t,start,end));};
            auto result=mx::fast::gated_delta_update(row(q),row(k),row(v),row(mx::expand_dims(decay,0)),row(mx::expand_dims(beta,0)),state);
            state=result[1];expected.push_back(result[0]);
            if(i+1<n) check("replay",state,gdn_replay(tape,i+1));
            check("state",state,i==n-1?out[1]:checkpoints.at(i));
        }
        check("y",mx::concatenate(expected,1),out[0]);
    }
    for(int n:{16,1024}){
        auto scores=mx::softmax(rnd({n,8}),1,true);
        auto idx=mx::astype(mx::abs(fp32(rnd({n*8},255.875))),mx::uint32);
        auto layout=route_permutation(idx);
        auto values=rnd({n*8,1,2048});
        check("routing",idx,mx::take(layout[0],layout[2],0));
        check("sorted",layout[0],mx::sort(idx));
        auto routed=mx::reshape(mx::take(values,layout[2],0),{n,8,2048});
        check("combine",combine_routes(values,layout[2],scores),mx::sum(routed*mx::expand_dims(scores,2),1));
    }
    for(float magnitude:{1.e-5f,.001f,.01f,.1f,1.f,10.f,100.f,50000.f}){
        for(int n:{1,3,4,64,512}){
            auto x=rnd({n,8192},magnitude),scale=fp32(rnd({4,2048}))+A(1.f);
            auto ref=mx::fast::rms_norm(mx::reshape(fp32(x),{n,4,2048}),nullopt,1e-6);
            check("grouped_norm",hc::grouped_norm(x,scale),fp16(ref*scale));
        }
    }
    for(int n:{1,4,256}){
        auto x=rnd({n,8192}),up=rnd({n,8192}),inject=rnd({n,4}),down=rnd({n,256});
        auto [mixed,gates]=hc::combine(x,up,inject);
        check("mixed",mixed,mx::mean(mx::reshape(mx::sigmoid(up)*x,{n,4,2048}),1));
        check("scales",gates,mx::expand_dims(mx::sigmoid(inject*halfval(.25f))*halfval(2),2));
        check("residual",hc::residual(x,mixed,gates),x+mx::reshape(mx::expand_dims(mixed,1)*gates,x.shape()));
        check("activate",hc::activate(down),silu(down*halfval(.25f)));
    }
    for(int offset:{16384,64512}){
        int n=24,m=(offset+n)/4;
        auto score=mx::abs(fp32(rnd({n,m})));
        auto cutoff=mx::floor_divide(mx::reshape(mx::arange(offset+1,offset+n+1),{n,1}),A(4));
        for(auto raw:{score,mx::zeros_like(score)}){
            auto masked=mx::where(mx::arange(m)<cutoff,raw,A(-INFINITY));
            auto expected=mx::slice(mx::argpartition(masked,m-512,1),{0,m-512},{n,m});
            auto selected=qsa_top_blocks(raw,offset);
            check("radix",selected,expected);
            check("radix-set",mx::sort(selected,1),mx::sort(expected,1));
        }
    }
    for(int offset:{2048,4095,8192,16384,64512}){
        for(int n:{1,2,3,4}){
            int length=offset+n;
            auto top=mx::broadcast_to(mx::arange(512,mx::uint32),{n,512});
            vector<uint8_t> expected(n*length);
            for(int i=0;i<n;i++){
                int end=offset+i+1;
                auto row=expected.begin()+i*length;
                fill(row,row+2048,1);
                fill(row+end-end%4,row+end,1);
            }
            check("decode_mask",qsa_decode_mask(top,offset),
                  A(expected.begin(),{1,1,n,length},mx::uint8));
        }
    }
    for(int axis:{0,2}){
        auto shape=[&](int n){return axis?mx::Shape{1,2,n,256}:mx::Shape{n,128};};
        auto prefix=rnd(shape(2174));
        optional<A> cache=prefix;
        auto draft=rnd(shape(4));
        auto initial=Cache::extend(cache,draft,axis,2174,true);
        mx::eval(initial);
        auto snapshot=*cache;
        auto replacement=rnd(shape(3));
        auto active=Cache::extend(cache,replacement,axis,2175,true);
        auto kept=mx::slice(initial,mx::Shape(initial.ndim(),0),shape(2175));
        check("rollback",active,mx::concatenate({kept,replacement},axis));
        check("snapshot",mx::slice(snapshot,mx::Shape(initial.ndim(),0),shape(2178)),mx::concatenate({prefix,draft},axis));
        auto tail=rnd(shape(1));
        check("single",Cache::extend(cache,tail,axis,2178,false),mx::concatenate({active,tail},axis));
        auto next=rnd(shape(4));
        auto left=mx::slice(active,mx::Shape(active.ndim(),0),shape(2176));
        check("page",Cache::extend(cache,next,axis,2176,true),mx::concatenate({left,next},axis));
    }
    if(argc==3){
        Weights w(argv[2]);
        // Cover both sides of each tile boundary, plus a second block for one expert.
        vector<int> routes;
        int expert=0;
        for(int count:{1,7,8,9,15,16,17,31,32,33,48,64}){
            routes.insert(routes.end(),count,expert++);
        }
        auto blocks=route_blocks(A(routes.begin(),{int(routes.size())},mx::int32));
        auto scheduled=route_permutation(A(routes.begin(),{int(routes.size())},mx::uint32),true);
        mx::eval(scheduled);
        int width=32;
        for(int i=0;i<scheduled[4].item<int>();i++){
            int rows=scheduled[3].data<int>()[3*i+2];
            int tile=rows<=8?8:rows<=16?16:32;
            if(rows<1 || rows>width) throw runtime_error("Unexpected tile order");
            width=tile;
        }
        for(auto side:{"gate_up","down_proj"}){
            string p=w.root+"layers.0.mlp.switch_mlp."+side;
            auto x=rnd({int(routes.size()),1,string(side)=="gate_up"?2048:512});
            auto run=[&](int variant,const vector<A>& plan){
                return omlx::quant_matmul::affine_gather_qmm_blocks(x,w.at(p+".weight"),
                    w.at(p+".scales"),w.at(p+".biases"),plan[0],plan[1],64,3,variant);
            };
            auto reference=run(31,blocks);
            check("small_m "+p,run(37,blocks),reference);
            check("scheduled "+p,run(37,{scheduled[3],scheduled[4]}),reference);
        }
        vector<int> prompt(64);
        iota(prompt.begin(),prompt.end(),1000);
        Session seed(w);
        mx::eval(seed.forward(prompt));
        auto restore=[&](Session& s){
            s.offset=seed.offset;
            s.prev=seed.prev;
            s.older=seed.older;
            s.ple_state=seed.ple_state;
            copy_n(seed.layers,40,s.layers);
        };
        vector<int> ids{813,493,1527,328};
        Session single(w);
        restore(single);
        vector<A> expected;
        for(int id:ids){
            auto logits=single.predict(single.forward({id}),w.root);
            mx::eval(logits);
            expected.push_back(logits);
        }
        for(int n:{2,3,4}){
            Session batch(w);
            restore(batch);
            auto hidden=batch.forward({ids.begin(),ids.begin()+n},true);
            auto logits=batch.predict(hidden,w.root);
            check("target_logits n="+to_string(n),logits,
                  mx::concatenate(vector<A>(expected.begin(),expected.begin()+n),0));
        }
        if(GABBRO_TRIAL>=3){
            for(int n:{2,3,4})for(int keep=1;keep<=n;keep++){
                vector<int> input(ids.begin(),ids.begin()+n);
                vector<int> predicted(input.begin()+1,input.end());
                predicted.push_back(90);
                predicted[keep-1]=90;
                Session batch(w),serial(w);
                restore(batch);
                restore(serial);
                mx::eval(batch.forward(input,true));
                if(batch.history.front().back().ndim()!=1) throw runtime_error("Expected GDN tape");
                auto state_ids=[&]{
                    vector<uintptr_t> result{batch.ple_state->id()};
                    for(int i=0;i<40;i++)if(i%4!=3){
                        result.push_back(batch.layers[i].state->id());
                        result.push_back(batch.layers[i].conv->id());
                    }
                    return result;
                };
                auto before=state_ids();
                int accepted=batch.verify_gpu(A(predicted.begin(),{n},mx::uint32),input);
                if(GABBRO_TRIAL>=5 && keep==n && before!=state_ids())
                    throw runtime_error("Full acceptance replaced forward state");
                if(lazy_gdn && keep==n){
                    for(int i=0;i<40;i++)if(i%4!=3 && batch.layers[i].state->status()!=A::Status::unscheduled)
                        throw runtime_error("Full state materialized before consumption");
                }
                if(accepted!=keep) throw runtime_error("Unexpected GPU prefix");
                if(GABBRO_TRIAL>=7 && keep<n && batch.layers[38].state->status()==A::Status::unscheduled)
                    throw runtime_error("Rollback was not submitted");
                batch.settle(input,accepted,seed.prev,seed.older,true);
                for(int i=0;i<keep;i++) mx::eval(serial.forward({input[i]}));
                for(int i=0;i<40;i++)if(i%4!=3){
                    check("gpu_state",*batch.layers[i].state,*serial.layers[i].state);
                    check("gpu_conv",*batch.layers[i].conv,*serial.layers[i].conv);
                }
                check("gpu_ple",*batch.ple_state,*serial.ple_state);
                check("gpu_next_logits",batch.predict(batch.forward({90}),w.root),
                      serial.predict(serial.forward({90}),w.root));
            }
        }
        for(int n:{2,3,4}){
            auto x=rnd({n,2048},1.7);
            auto idx=mx::astype(mx::abs(fp32(rnd({n,8},255.875))),mx::uint32);
            auto scores=mx::softmax(rnd({n,8}),1,true);
            vector<uint32_t> slots;
            for(int t=0;t<n;t++)for(int j=0;j<8;j++)
                slots.push_back((j+t)%8);
            auto repeated=A(slots.begin(),{n,8},mx::uint32);
            auto name=w.root+"layers.0.mlp.";
            check("repeated_experts",verify::window(w,name,x,repeated,scores,false),
                  verify::window(w,name,x,repeated,scores,true));
            if constexpr(GABBRO_TRIAL>=12){
                verify::Resident hot;
                hot.prepare(w,name,mx::reshape(A(uint32_t(3)),{1}));
                mx::eval(hot.buffers);
                auto id=hot.buffers[1].id();
                for(int pass=0;pass<2;pass++){
                    auto a=rnd({n,2048},1.7);
                    check("resident_hit",verify::window(w,name,a,repeated,scores,true,&hot),
                          verify::window(w,name,a,repeated,scores,true));
                }
                if(hot.buffers[1].id()!=id) throw runtime_error("Expert repacked");
                hot.prepare(w,name,mx::reshape(A(uint32_t(250)),{1}));
                check("resident_miss",verify::window(w,name,x,repeated,scores,true,&hot),
                      verify::window(w,name,x,repeated,scores,true));
            }
            Session window(w);
            window.verifying=true;
            for(int i=0;i<40;i++){
                string p=w.root+"layers."+to_string(i)+".mlp.";
                vector<A> serial;
                for(int j=0;j<n;j++) serial.push_back(single.moe(p,rows(x,j,j+1)));
                check("router n="+to_string(n)+" layer="+to_string(i),
                      window.moe(p,x),mx::concatenate(serial,0));
                check("verify_qmm n="+to_string(n)+" layer="+to_string(i),
                      verify::window(w,p,x,idx,scores,false),
                      verify::window(w,p,x,idx,scores,true));
            }
        }
    }
    return errors?1:0;
}
