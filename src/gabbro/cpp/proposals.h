#pragma once
#include "model.h"
#include <set>

// Only a target-confirmed sibling may supply the next window's first draft.
struct DraftTree {
    int sibling=-1,child=-1;
    static pair<int,int> roots(const A& logits){
        auto flat=mx::reshape(logits,{-1});
        auto winner=mx::argmax(flat);
        auto other=mx::argmax(mx::where(mx::equal(mx::arange(int(flat.size())),winner),
                                         A(-numeric_limits<float>::infinity()),fp32(flat)));
        auto gap=fp32(mx::take(flat,winner,0)-mx::take(flat,other,0));
        mx::eval({winner,other,gap});
        int second=int(other.item<uint32_t>());
        if(gap.item<float>()>1.f || second==248044 || second==248046) second=-1;
        return {int(winner.item<uint32_t>()),second};
    }
    int follow(const vector<int>& confirmed){
        int token=confirmed.size()==1 && confirmed[0]==sibling?child:-1;
        sibling=child=-1;
        return token;
    }
};

// Only draft proposals use a shortlist. Target verification always uses all rows.
struct DraftHead {
    vector<int> recent,extra;
    vector<A> cached;
    int credit=0,prefix=0;
    size_t refresh=0;

    explicit DraftHead(const vector<int>& ids):recent(ids){}
    void observe(const vector<int>& ids,int tried){
        recent.insert(recent.end(),ids.begin(),ids.end());
        int accepted=int(ids.size())-1;
        credit=accepted<tried?max(-4,credit-3):min(12,credit+accepted);
    }
    int predict(const Session& session,const A& hidden){
        if(credit<=-3) return mx::argmax(session.predict(hidden,"mtp.")).item<int>();
        auto x=session.mix("mtp.hyper_connection_mixer.",hidden,false).first;
        int n=credit>=6?65536:81920;
        if(prefix!=n || recent.size()>=refresh){
            prefix=n;
            set<int> seen;
            for(size_t i=recent.size();i>0 && i+8192>recent.size() && seen.size()<1024;i--)
                if(recent[i-1]>=prefix) seen.insert(recent[i-1]);
            extra.assign(seen.begin(),seen.end());
            while(extra.size()%8) extra.push_back(extra.back());
            cached.clear();
            if(!extra.empty()){
                A ids(extra.begin(),{int(extra.size())},mx::int32);
                for(string key:{"weight","scales","biases"})
                    cached.push_back(mx::take(session.w.at("language_model.lm_head."+key),ids,0));
            }
            refresh=recent.size()+32;
        }
        auto first=[&](string key){return rows(session.w.at("language_model.lm_head."+key),0,n);};
        auto y=mx::quantized_matmul(x,first("weight"),first("scales"),first("biases"),true,64,6);
        if(!cached.empty()){
            auto z=mx::quantized_matmul(x,cached[0],cached[1],cached[2],true,64,6);
            y=mx::concatenate({y,z},1);
        }
        int id=mx::argmax(y).item<int>();
        return id<n?id:extra.at(id-n);
    }
};

// Time in seconds. Priors come from the isolated M1 Max 0..3 verification sweep.
struct CompletionPolicy {
    int limit,round=0,pause=0,backoff=24,off=0;
    double cost[4]={.0242,.0365,.049,.0615};
    double hit[3]={3,3,3},seen[3]={4,4,4};
    bool probing=false;
    CompletionPolicy(int maximum,int context):limit(std::clamp(maximum,0,3)){
        double extra=.001*std::min(8.,std::max(0.,(context-512)/1024.));
        for(auto& c:cost)c+=extra;
    }
    int choose(int left){
        probing=false;
        if(left<=1||!limit)return 0;
        if(pause>0){--pause;return 0;}
        if(off){
            if(left<12)return 0;
            probing=true;
            return std::min(limit,2);
        }
        if(!round)return std::min({limit,2,left-1});
        // Expected completion time. A rejection at position j advances j+1 tokens.
        int n=std::min(left,32);
        double value[33]={};
        int choice=0;
        for(int r=1;r<=n;r++){
            int best=0;
            double v=cost[0]+value[r-1],survive=1,failed=0;
            for(int d=1;d<=limit&&d<r;d++){
                double p=hit[d-1]/seen[d-1];
                failed+=survive*(1-p)*value[r-d];
                survive*=p;
                double t=cost[d]+failed+survive*value[r-d-1];
                if(t<v){best=d;v=t;}
            }
            value[r]=v;choice=best;
        }
        if(!choice&&left>3)pause=backoff-1;
        return choice;
    }
    void record(int d,int accepted,double elapsed,bool lookup){
        if(lookup)return;
        if(round++ && !probing)
            cost[d]+=.15*(std::clamp(elapsed,.65*cost[d],1.45*cost[d])-cost[d]);
        if(!d){off++;return;}
        if(probing){
            if(accepted<d){
                backoff=std::min(96,2*backoff);pause=backoff-1;
            }else{
                for(int j=0;j<3;j++){hit[j]=1.5;seen[j]=2;}
                backoff=24;
            }
        }
        off=0;
        for(int j=0;j<d&&j<=accepted;j++){
            hit[j]=hit[j]*.90+(j<accepted);
            seen[j]=seen[j]*.90+1;
        }
    }
};

// Estimate useful tokens per second for each verification depth.
// Reprice using this request's recent timings and conditional acceptance rates.
struct DepthPolicy {
    int maximum,rounds=0;
    double cost[4]={.031,.041,.049,.057};
    double hit[3]={3,3,3},seen[3]={4,4,4};

    explicit DepthPolicy(int limit):maximum(limit){}
    int choose() const {
        if(!maximum || rounds==0) return maximum;
        if(rounds%16==0) return 1;
        double best=1/cost[0],tokens=1,prob=1;
        int choice=0;
        for(int i=1;i<=maximum;i++){
            prob*=hit[i-1]/seen[i-1];
            tokens+=prob;
            if(tokens/cost[i]>best){
                best=tokens/cost[i];
                choice=i;
            }
        }
        return choice;
    }
    void record(int tried,int accepted,double elapsed){
        if(rounds++>0) cost[tried]=.8*cost[tried]+.2*clamp(elapsed,.01,.10);
        for(int i=0;i<tried && i<=accepted;i++){
            seen[i]=.88*seen[i]+1;
            hit[i]=.88*hit[i]+(i<accepted);
        }
    }
};

// Hashes only narrow the search. Check every token before proposing a
// continuation, then let the target decide how much of it to commit.
class PromptLookup {
    static constexpr bool multi=GABBRO_TRIAL>=8;
    static constexpr int minimum=multi?4:16,maximum=64;
    const vector<int>& source;
    using Index=unordered_map<uint64_t,vector<int>>;
    Index ends,generated;
    vector<int> emitted;
    static uint64_t key(const vector<int>& tokens,int end){
        uint64_t code=0;
        for(int i=end-minimum;i<end;i++) code=code*1000003+tokens[i];
        return code;
    }
public:
    bool needs_confirmation=false;
    explicit PromptLookup(const vector<int>& prompt):source(prompt){}
    void append(int token){
        int n=int(emitted.size());
        if constexpr(multi){
            if(n>=minimum) generated[key(emitted,n)].push_back(n);
        }
        emitted.push_back(token);
    }
    int propose(vector<int>& window,int limit){
        needs_confirmation=false;
        int n=int(emitted.size());
        if(limit<=0 || n<minimum) return 0;
        if(ends.empty() && source.size()>minimum)
            for(int i=minimum;i<int(source.size());i++) ends[key(source,i)].push_back(i);
        auto hash=key(emitted,n);
        const vector<int>* chosen=nullptr;
        int best=minimum-1,end=0,available=0;
        auto inspect=[&](const Index& index,const vector<int>& tokens){
            auto it=index.find(hash);
            if(it==index.end()) return;
            int visited=0;
            for(auto pos=it->second.rbegin();pos!=it->second.rend();++pos){
                if(multi && ++visited>32) break;
                int length=0;
                while(length<min({maximum,n,*pos}) && emitted[n-1-length]==tokens[*pos-1-length]) length++;
                if(length<minimum || length<best) continue;
                if(length>best){
                    best=length;
                    chosen=&tokens;
                    end=*pos;
                    available=min(limit,int(tokens.size())-end);
                }else if(multi){
                    // Equally long contexts can only propose their common continuation.
                    int same=0;
                    while(same<available && *pos+same<int(tokens.size()) &&
                          (*chosen)[end+same]==tokens[*pos+same]) same++;
                    available=same;
                }
                if(!multi && best==min(n,maximum)) break;
            }
        };
        inspect(ends,source);
        if constexpr(multi) inspect(generated,emitted);
        for(int i=0;i<available;i++){
            int candidate=(*chosen)[end+i];
            if(candidate==248046 || candidate==248044) break;
            window.push_back(candidate);
        }
        needs_confirmation=multi && best<16 && window.size()>1;
        return int(window.size())-1;
    }
};
