#pragma once
#include "model.h"
#include "metal_head.h"
#include <set>

// Only draft proposals use a shortlist. Target verification always uses all rows.
struct DraftHead {
    vector<int> recent,extra;
    optional<A> selection;
    int credit=0,prefix=0;
    int requested=rattle::rattle_draft_vocab(0,0,0,0,0);
    size_t refresh=0;

    explicit DraftHead(const vector<int>& ids):recent(ids){}
    void observe(const vector<int>& ids,int tried,bool adapted){
        recent.insert(recent.end(),ids.begin(),ids.end());
        int accepted=int(ids.size())-1;
        bool rejected=accepted<tried;
        credit=rejected?max(-4,credit-3):min(12,credit+accepted);
        requested=rattle::rattle_draft_vocab(credit<=-3,credit>=6,adapted,rejected,ids.back());
        if(rejected && ids.back()>=requested && !binary_search(extra.begin(),extra.end(),ids.back()))
            refresh=0;
    }
    int predict(const Session& session,const A& hidden){
        if(requested==248320 && !session.w.adapters.empty()) return native::top_tokens(session.predict(hidden,"mtp.")).item<uint32_t>();
        int n=requested;
        if(prefix!=n || recent.size()>=refresh){
            prefix=n;
            set<int> seen;
            for(size_t i=recent.size();i>0 && i+8192>recent.size() && seen.size()<1024;i--)
                if(recent[i-1]>=prefix && recent[i-1]<248320) seen.insert(recent[i-1]);
            extra.assign(seen.begin(),seen.end());
            while(extra.size()%8) extra.push_back(extra.back());
            vector<int> layout{n,n+int(extra.size())};
            layout.insert(layout.end(),extra.begin(),extra.end());
            selection.emplace(layout.begin(),gbr::Shape{int(layout.size())},gbr::int32);
            refresh=recent.size()+32;
        }
        auto x=session.w.adapters.empty()?native::draft_mix(session.w,"mtp.hyper_connection_mixer.",hidden,false).first:
            session.mix("mtp.hyper_connection_mixer.",hidden,false).first;
        auto result=native::draft_head(session.w,x,*selection,n+int(extra.size()));
        int id=result[1].item<uint32_t>();
        return id<n?id:extra.at(id-n);
    }
};

struct CompletionPolicy {
    int limit,round=0,pause=0,backoff=24,off=0;
    double cost[4]={};
    double hit[3]={3,3,3},seen[3]={4,4,4};
    bool probing=false;
    explicit CompletionPolicy(int maximum):limit(maximum){}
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
        // The first window includes graph setup. Time each legal depth
        // before comparing its expected completion cost.
        for(int d=1;d<=limit && d<left;d++) if(!cost[d]) return d;
        if(!cost[0]) return 0;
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
        if(round++ && !probing){
            if(!cost[d]){
                cost[d]=elapsed;
                if(!d) return;
            }else cost[d]+=.15*(std::clamp(elapsed,.65*cost[d],1.45*cost[d])-cost[d]);
        }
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
    static constexpr int minimum=16,maximum=64;
    const vector<int>& source;
    unordered_map<uint64_t,vector<int>> ends;
    vector<int> emitted;
    static uint64_t key(const vector<int>& tokens,int end){
        uint64_t code=0;
        for(int i=end-minimum;i<end;i++) code=code*1000003+tokens[i];
        return code;
    }
public:
    explicit PromptLookup(const vector<int>& prompt):source(prompt){}
    void append(int token){emitted.push_back(token);}
    int propose(vector<int>& window,int limit){
        int n=int(emitted.size());
        if(!limit || n<minimum || source.size()<=minimum) return 0;
        if(ends.empty())
            for(int i=minimum;i<int(source.size());i++) ends[key(source,i)].push_back(i);
        auto it=ends.find(key(emitted,n));
        if(it==ends.end()) return 0;
        int best=minimum-1,end=0;
        for(auto pos=it->second.rbegin();pos!=it->second.rend();++pos){
            int length=0;
            while(length<min({maximum,n,*pos}) && emitted[n-1-length]==source[*pos-1-length]) length++;
            if(length>best){best=length;end=*pos;}
            if(best==min(n,maximum)) break;
        }
        if(!end) return 0;
        for(int i=0;i<limit && end+i<int(source.size());i++){
            int candidate=source[end+i];
            if(candidate==248046 || candidate==248044) break;
            window.push_back(candidate);
        }
        return int(window.size())-1;
    }
};
