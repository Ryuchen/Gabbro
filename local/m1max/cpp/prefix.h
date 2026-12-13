#pragma once
#include "dense.h"
#include <list>

// Snapshots are immutable MLX array handles. Never reconstruct a recurrent
// state by slicing another branch's longer KV cache.
struct Prefix {
    struct Snapshot {
        vector<int> tokens;
        vector<Cache> layers;
        Cache draft;
        optional<A> ple,hidden;
        int prev=0,older=0,draft_offset=0;
        bool speculative=false;
        size_t bytes() const {
            size_t total=tokens.size()*sizeof(int);
            auto add=[&](const optional<A>& v){if(v) total+=v->nbytes();};
            auto account=[&](const Cache& c){add(c.conv);add(c.state);add(c.keys);add(c.values);add(c.index);};
            for(auto& c:layers) account(c);
            account(draft);add(ple);add(hidden);
            return total;
        }
    };
    struct Node {
        vector<int> edge;
        unordered_map<int,unique_ptr<Node>> children;
        Snapshot* value=nullptr;
        void insert(Snapshot& entry,size_t i=0){
            auto& ids=entry.tokens;
            if(i==ids.size()){value=&entry;return;}
            auto& child=children[ids[i]];
            if(!child){
                child=make_unique<Node>();
                child->edge.assign(ids.begin()+i,ids.end());
                child->value=&entry;
                return;
            }
            auto& label=child->edge;
            size_t match=0;
            while(match<label.size() && i+match<ids.size() && label[match]==ids[i+match]) match++;
            if(match<label.size()){
                auto parent=make_unique<Node>();
                parent->edge.assign(label.begin(),label.begin()+match);
                label.erase(label.begin(),label.begin()+match);
                int tail=label.front();
                parent->children.emplace(tail,std::move(child));
                child=std::move(parent);
            }
            child->insert(entry,i+match);
        }
        Snapshot* longest(const vector<int>& ids) const {
            auto node=this;
            Snapshot* hit=nullptr;
            for(size_t i=0;i<ids.size();){
                auto it=node->children.find(ids[i]);
                if(it==node->children.end()) break;
                node=it->second.get();
                auto& edge=node->edge;
                if(edge.size()>ids.size()-i || !equal(edge.begin(),edge.end(),ids.begin()+i)) break;
                i+=edge.size();
                if(node->value) hit=node->value;
            }
            return hit;
        }
    };
    list<Snapshot> lru;
    Node root[2];
    size_t bytes=0;
    size_t latest() const {return lru.empty()?0:lru.front().tokens.size();}
    size_t probe(const vector<int>& ids,bool mtp) const {
        auto hit=root[mtp].longest(ids);
        return hit?hit->tokens.size():0;
    }
    Snapshot* lookup(const vector<int>& ids,bool mtp){
        auto hit=root[mtp].longest(ids);
        if(hit){
            auto it=find_if(lru.begin(),lru.end(),[&](auto& item){return &item==hit;});
            lru.splice(lru.begin(),lru,it);
        }
        return hit;
    }
    void store(Snapshot entry){
        size_t size=entry.bytes();
        size_t budget=min<size_t>(2ULL<<30,mx::get_memory_limit()/16);
        if(size>budget) return;
        bytes+=size;
        lru.push_front(std::move(entry));
        if(bytes<=budget && lru.size()<=8){
            root[lru.front().speculative].insert(lru.front());
            return;
        }
        while(bytes>budget || lru.size()>8){
            bytes-=lru.back().bytes();
            lru.pop_back();
        }
        root[0]=Node{};root[1]=Node{};
        for(auto& item:lru) root[item.speculative].insert(item);
    }
    static bool checkpoint(int end,int size,int chunk){
        return end==size || (end>=1024 && end%chunk==0 && (end&(end-1))==0);
    }
    void save(const Session& s,const vector<int>& ids,const A& tail,bool mtp){
        Snapshot item;
        item.tokens.assign(ids.begin(),ids.begin()+s.offset);
        item.layers.assign(begin(s.layers),end(s.layers));
        item.prev=s.prev;item.older=s.older;item.ple=s.ple_state;
        item.draft=s.draft_cache;item.draft_offset=s.draft_offset;
        item.hidden=tail;item.speculative=mtp;
        store(std::move(item));
    }
    optional<A> restore(Session& s,const vector<int>& ids,bool mtp){
        auto hit=lookup(ids,mtp);
        if(!hit) return nullopt;
        copy_n(hit->layers.begin(),40,s.layers);
        s.prev=hit->prev;s.older=hit->older;s.ple_state=hit->ple;
        s.draft_cache=hit->draft;s.draft_offset=hit->draft_offset;
        s.offset=int(hit->tokens.size());
        return hit->hidden;
    }
};
