#include "decode.h"
#include "host.h"
#include <random>
#include <malloc/malloc.h>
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
static void check_ple(const Weights::PleTables& p){
    vector<int> ids{248319,813,493,1527,248044,328,9};
    for(int i=0;i<512;i++) ids.push_back(i*479);
    auto packed=ple_gather(A(ids.begin(),{int(ids.size())},mx::int32),
                           p.mult,p.sizes,p.offsets,p.weights,p.scales,p.biases);
    mx::eval(packed);
    auto mult=p.mult.data<uint64_t>();
    int prev=ids[1],older=ids[0];
    size_t r=0;
    for(size_t t=2;t<ids.size();t++){
        uint64_t hash=ids[t]*mult[0] ^ prev*mult[1];
        for(int h=0;h<16;h++,r++){
            if(h==8) hash^=older*mult[2];
            size_t row=p.offsets.data<uint64_t>()[h]+hash%p.sizes.data<uint64_t>()[h];
            if(memcmp(packed[0].data<uint32_t>()+16*r,p.weights.data<uint32_t>()+16*row,64) ||
               memcmp(packed[1].data<uint16_t>()+4*r,p.scales.data<uint16_t>()+4*row,8) ||
               memcmp(packed[2].data<uint16_t>()+4*r,p.biases.data<uint16_t>()+4*row,8))
                throw runtime_error("PLE row mismatch at "+to_string(r));
        }
        older=ids[t]==248044?248044:prev;
        prev=ids[t];
    }
}
static void check_json_lifetime(){
    // A reference count reaching zero does not prove that nested containers were freed.
    auto parse=[]{
        auto doc=own(json_tokener_parse(R"({"vocab":{"token":7},"merges":[["a","b"]]})"));
    };
    parse();
    malloc_statistics_t before{},after{};
    malloc_zone_statistics(nullptr,&before);
    for(int i=0;i<1024;++i) parse();
    malloc_zone_statistics(nullptr,&after);
    if(after.blocks_in_use>before.blocks_in_use+128)
        throw runtime_error("Nested JSON allocations retained after release. Check the linked json-c build.");
    cout<<"PASS nested JSON allocation lifetime"<<endl;
}
int main(int argc,char** argv){
    auto local=studio_host();
    check_json_lifetime();
    MemoryBudget small{1024,1000};
    if(small.prefix_limit()!=24 || MemoryBudget{1024,1025}.remaining()!=0)
        throw runtime_error("Incorrect memory headroom");
    small.check("PLE",23);
    bool rejected=false;
    try{ small.check("PLE",24); }
    catch(const invalid_argument&){ rejected=true; }
    if(!rejected) throw runtime_error("Accepted oversized PLE allocation");
    for(auto field:{&StudioHost::gpu,&StudioHost::performance,&StudioHost::efficiency}){
        auto other=local;
        ++(other.*field);
        if(other.supported()) return 1;
    }
    local.memory/=2;
    if(local.supported()) return 1;
    local=studio_host();
    local.model.clear();
    if(local.supported()) return 1;
    local=studio_host();
    local.chip.clear();
    if(local.supported()) return 1;
    for(string prefix:{"language_model.model.","model.language_model.","language_model.","model.",""}){
        if(Weights::tensor_name(prefix+"mtp.fc_embedding.scales")!="mtp.fc_embedding.scales") return 1;
    }
    if(Weights::tensor_name("language_model.model.layers.1")!="language_model.model.layers.1") return 1;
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
        vector<A> expected;
        for(int i=0;i<n;i++){
            auto row=[&](A t){auto end=t.shape();auto start=end;fill(start.begin(),start.end(),0);start[1]=i;end[1]=i+1;return mx::contiguous(mx::slice(t,start,end));};
            auto result=mx::fast::gated_delta_update(row(q),row(k),row(v),row(mx::expand_dims(decay,0)),row(mx::expand_dims(beta,0)),state);
            state=result[1];expected.push_back(result[0]);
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
        if(!w.resident || !w.files.empty() || !w.tables.empty() ||
           w.resident->bytes()!=size_t(w.resident->weights.shape(0))*80)
            throw runtime_error("PLE residency mismatch");
        check_ple(*w.resident);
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
