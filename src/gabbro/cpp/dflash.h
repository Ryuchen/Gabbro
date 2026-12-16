#pragma once
#include "model.h"
#include "metal_head.h"
#include <numeric>

struct FlashWeights {
    unordered_map<string,A> data;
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
    }
    const A& tensor(const string& key,gbr::Shape shape) const {
        auto it=data.find(key);
        if(it==data.end() || it->second.shape()!=shape) throw invalid_argument("Invalid DFlash2 tensor "+key);
        return it->second;
    }
};

// The cache contains only confirmed target positions. Proposal keys are local to one block.
struct FlashDraft {
    using Vec=vector<float>;
    const FlashWeights& weights;
    struct KV {Vec keys,values;};
    array<KV,5> cache;
    int offset=0;
    explicit FlashDraft(const FlashWeights& weights):weights(weights){}
    static A matrix(const Vec& x,int width){
        return A(x.begin(),{int(x.size()/width),width},gbr::float16);
    }
    Vec project(const string& key,const Vec& x,int out,int width=2048) const {
        auto& w=weights.tensor(key+".weight",{out,width});
        return native::token_scores(native::dense_projection(matrix(x,width),w));
    }
    void normalize(Vec& x,const string& name,int width=2048) const {
        auto gamma=weights.tensor(name+".weight",{width}).data<__fp16>();
        for(size_t i=0;i<x.size();i+=width){
            float sum=0;
            for(int j=0;j<width;j++) sum+=x[i+j]*x[i+j];
            float inv=1/sqrtf(sum/width+1e-6f);
            for(int j=0;j<width;j++) x[i+j]*=inv*gamma[j];
        }
    }
    void rotate(Vec& x,const string& norm,int start,int heads) const {
        normalize(x,norm,128);
        for(int i=0;i<int(x.size())/(heads*128);i++){
            for(int j=0;j<64;j++){
                double angle=(start+i)*pow(1.e7,-double(j)/64);
                float c=cos(angle),s=sin(angle);
                for(int h=0;h<heads;h++){
                    auto a=x.data()+(i*heads+h)*128+j;
                    float left=*a;
                    *a=left*c-a[64]*s;
                    a[64]=left*s+a[64]*c;
                }
            }
        }
    }
    static string layer(int i){return "layers."+to_string(i)+".";}
    KV kv(const string& p,const Vec& x,int start) const {
        KV result{project(p+"k_proj",x,256),project(p+"v_proj",x,256)};
        rotate(result.keys,p+"k_norm",start,2);
        return result;
    }
    void commit(const vector<A>& captures,int count){
        int n=min(2047,count);
        Vec hidden(n*10240);
        for(int i=0;i<5;i++){
            auto part=native::token_scores(rows(captures.at(i),count-n,count));
            if(part.size()!=size_t(n)*2048) throw runtime_error("DFlash2 capture shape");
            for(int j=0;j<n;j++) copy_n(part.data()+j*2048,2048,hidden.data()+j*10240+i*2048);
        }
        auto ctx=project("fc",hidden,2048,10240);
        normalize(ctx,"hidden_norm");
        for(int i=0;i<5;i++){
            auto add=kv(layer(i)+"self_attn.",ctx,offset+count-n);
            auto append=[](Vec& dest,const Vec& src){
                int drop=int(dest.size()+src.size())-2047*256;
                if(drop>0) dest.erase(dest.begin(),dest.begin()+drop);
                dest.insert(dest.end(),src.begin(),src.end());
            };
            append(cache[i].keys,add.keys);
            append(cache[i].values,add.values);
        }
        offset+=count;
    }
    Vec attention(int i,const Vec& x) const {
        auto p=layer(i)+"self_attn.";
        auto q=project(p+"q_proj",x,2048);
        rotate(q,p+"q_norm",offset,16);
        auto local=kv(p,x,offset);
        const auto& ctx=cache[i];
        int n=int(ctx.keys.size()/256);
        Vec result(x.size()),scores(2048);
        for(int row=0;row<int(x.size()/2048);row++) for(int h=0;h<16;h++){
            int end=n+row+1,start=max(0,end-2048),base=row*2048+h*128;
            auto at=[&](int j,const Vec& known,const Vec& extra){
                return (j<n?known.data()+256*j:extra.data()+256*(j-n))+(h/8)*128;
            };
            float best=-INFINITY;
            for(int j=start;j<end;j++){
                auto k=at(j,ctx.keys,local.keys);
                float score=0;
                for(int a=0;a<128;a++) score+=k[a]*q[base+a];
                scores[j-start]=score/sqrtf(128);
                best=max(best,scores[j-start]);
            }
            float sum=0;
            for(int j=start;j<end;j++){
                float mass=expf(scores[j-start]-best);
                sum+=mass;
                auto v=at(j,ctx.values,local.values);
                for(int a=0;a<128;a++) result[base+a]+=mass*v[a];
            }
            for(int a=0;a<128;a++) result[base+a]/=sum;
        }
        return project(p+"o_proj",result,2048);
    }
    void block(Vec& x,int i,bool mlp) const {
        string p=layer(i),conv=p+(mlp?"mlp_conv.":"attention_conv.");
        auto base=weights.tensor(conv+"base_kernel",{2,2,2048}).data<__fp16>();
        Vec y=x;
        normalize(y,p+(mlp?"post_attention_layernorm":"input_layernorm"));
        auto dyn=project(conv+"kernel_projection",y,512);
        auto apply=[&](int side){
            for(int j=int(y.size())-1;j>=0;j--){
                int k=j%2048;
                auto b=base+side*4096+k;
                auto d=dyn.data()+j/2048*512+side*256+k/16;
                y[j]=(b[0]+d[0])*y[j]+(j>=2048?(b[2048]+d[128])*y[j-2048]:0);
            }
        };
        apply(0);
        if(mlp){
            auto gate=project(p+"mlp.gate_proj",y,6144);
            auto up=project(p+"mlp.up_proj",y,6144);
            for(size_t j=0;j<up.size();j++) up[j]*=gate[j]/(1+expf(-gate[j]));
            y=project(p+"mlp.down_proj",up,2048,6144);
        }else y=attention(i,y);
        apply(1);
        for(size_t j=0;j<x.size();j++) x[j]+=y[j];
    }
    void propose(const Weights& target,vector<int>& input,int count) const {
        vector<int> ids(count+1,248077);
        ids[0]=input.front();
        auto x=native::token_scores(native::token_streams<1>(target,A(ids.begin(),{count+1},gbr::int32)));
        for(int i=0;i<5;i++){
            block(x,i,false);
            block(x,i,true);
        }
        x.erase(x.begin(),x.begin()+2048);
        normalize(x,"norm");
        auto logits=native::token_scores(target.linear("language_model.lm_head",matrix(x,2048),true));
        auto edges=project("candidate_selector.hidden_projection",x,256);
        auto prev=weights.tensor("candidate_selector.predecessor_codebook",{248320,256}).data<__fp16>();
        auto next=weights.tensor("candidate_selector.successor_codebook",{248320,256}).data<__fp16>();
        vector<int> order(248320);
        iota(order.begin(),order.end(),0);
        for(int row=0;row<count;row++){
            auto score=logits.data()+row*248320;
            partial_sort(order.begin(),order.begin()+16,order.end(),[&](int a,int b){return score[a]>score[b];});
            float best=-INFINITY;
            int id=order[0];
            for(int a=0;a<16;a++){
                int k=order[a];
                float value=score[k];
                for(int j=0;j<256;j++) value+=edges[row*256+j]*prev[input.back()*256+j]*next[k*256+j];
                if(value>best){best=value;id=k;}
            }
            input.push_back(id);
            if(id==248046 || id==248044) break;
        }
    }
};

