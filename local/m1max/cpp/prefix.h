#pragma once
#include "dense.h"
#include <list>
#include <bit>
#include <CommonCrypto/CommonDigest.h>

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
    // Each entry owns a complete recurrent snapshot. Only exact checkpoints
    // are reusable. Never truncate a recurrent state to a shorter prefix.
    string cache_id;
    size_t expected_layers=0;
    optional<Snapshot> disk_hit;
    static string digest(const string& data){
        unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(data.data(),CC_LONG(data.size()),bytes);
        string text;
        for(auto byte:bytes){
            text+="0123456789abcdef"[byte>>4];
            text+="0123456789abcdef"[byte&15];
        }
        return text;
    }
    void configure(const string& model,const string& adapter,size_t count,int mode){
        if(!server_options.disk)return;
        expected_layers=count;
        string identity="v1:"+to_string(mode);
        for(auto& path:{model,adapter}){
            if(path.empty())continue;
            identity+=filesystem::canonical(path).string();
            vector<filesystem::path> paths;
            if(filesystem::is_directory(path)){
                for(auto& f:filesystem::directory_iterator(path))if(f.is_regular_file())paths.push_back(f.path());
            }else paths.push_back(path);
            sort(paths.begin(),paths.end());
            for(auto& f:paths)identity+=f.filename().string()+":"+to_string(filesystem::file_size(f))+":"+to_string(chrono::duration_cast<chrono::nanoseconds>(filesystem::last_write_time(f).time_since_epoch()).count());
        }
        cache_id=digest(identity);
    }
    filesystem::path location(const vector<int>& ids,size_t n,bool mtp)const{
        auto key=cache_id+(mtp?"m":"b")+string(reinterpret_cast<const char*>(ids.data()),n*sizeof(int));
        return server_options.ssd/("prefix-"+digest(key)+".safetensors");
    }
    static void prune(size_t incoming){
        auto limit=server_options.disk;
        size_t used=incoming;
        vector<pair<filesystem::file_time_type,filesystem::path>> files;
        for(auto& file:filesystem::directory_iterator(server_options.ssd)){
            auto name=file.path().filename().string();
            if(file.is_symlink()||!file.is_regular_file()||!name.starts_with("prefix-")||!name.ends_with(".safetensors")||name.size()!=83)continue;
            used+=file.file_size();
            files.emplace_back(file.last_write_time(),file.path());
        }
        if(used<=limit)return;
        sort(files.begin(),files.end());
        for(auto& [time,path]:files){
            auto size=filesystem::file_size(path);
            if(filesystem::remove(path))used-=size;
            if(used<=limit)break;
        }
    }
    template<class F>static void slots(Snapshot& s,F visit){
        auto layer=[&](string name,Cache& c){
            visit(name+"k",c.keys);visit(name+"v",c.values);visit(name+"c",c.conv);
            visit(name+"s",c.state);visit(name+"i",c.index);
        };
        for(size_t i=0;i<s.layers.size();i++)layer(to_string(i),s.layers[i]);
        layer("draft",s.draft);visit("ple",s.ple);visit("hidden",s.hidden);
    }
    void persist(Snapshot& s){
        if(cache_id.empty()||s.bytes()>server_options.disk||s.layers.size()!=expected_layers)return;
        auto file=location(s.tokens,s.tokens.size(),s.speculative);
        auto tmp=file.string()+"."+to_string(getpid())+".tmp.safetensors";
        try{
            if(filesystem::exists(file))return;
            unordered_map<string,A> arrays;
            slots(s,[&](string key,optional<A>& v){if(v)arrays.emplace(key,mx::contiguous(*v));});
            mx::save_safetensors(tmp,std::move(arrays),{{"key",file.filename().string()},{"layers",to_string(expected_layers)},
                {"older",to_string(s.older)},{"prev",to_string(s.prev)},{"offset",to_string(s.draft_offset)}});
            auto bytes=filesystem::file_size(tmp);
            if(bytes>server_options.disk){filesystem::remove(tmp);return;}
            prune(bytes);
            filesystem::rename(tmp,file);
        }catch(const exception& e){
            error_code ec;filesystem::remove(tmp,ec);
            cerr<<"SSD cache write skipped: "<<e.what()<<"\n";
        }
    }
    size_t disk_probe(const vector<int>& ids,bool mtp)const{
        if(cache_id.empty())return 0;
        for(size_t n=ids.size();n>0;n=bit_floor(n-1)){
            if(n!=ids.size()&&n<1024)break;
            error_code ec;
            if(filesystem::is_regular_file(location(ids,n,mtp),ec))return n;
        }
        return 0;
    }
    void clear_hot(){
        bytes=0;lru.clear();disk_hit.reset();
        root[0]=Node{};root[1]=Node{};
    }
    Snapshot* from_disk(const vector<int>& ids,bool mtp,size_t after){
        if(cache_id.empty()||ids.empty()||after==ids.size())return nullptr;
        disk_hit.reset();
        for(size_t n=ids.size();n>after;n=bit_floor(n-1)){
            if(n!=ids.size()&&n<1024)break;
            auto file=location(ids,n,mtp);
            try{
                if(!filesystem::is_regular_file(file)||filesystem::is_symlink(file)||filesystem::file_size(file)>server_options.disk)continue;
                auto [arrays,meta]=mx::load_safetensors(file.string());
                if(meta.at("key")!=file.filename().string()||meta.at("layers")!=to_string(expected_layers))continue;
                Snapshot s;
                s.layers.resize(expected_layers);s.speculative=mtp;s.tokens.assign(ids.begin(),ids.begin()+n);
                s.prev=stoi(meta.at("prev"));s.older=stoi(meta.at("older"));s.draft_offset=stoi(meta.at("offset"));
                if(s.draft_offset<0||size_t(s.draft_offset)>n)continue;
                slots(s,[&](string key,optional<A>& v){if(arrays.contains(key))v=arrays.at(key);});
                if(!s.hidden||any_of(s.layers.begin(),s.layers.end(),[](auto& c){return !(c.keys&&c.values)&&!(c.conv&&c.state);}))continue;
                vector<A> values;for(auto& [key,v]:arrays)values.push_back(v);
                mx::eval(values);
                error_code ec;filesystem::last_write_time(file,filesystem::file_time_type::clock::now(),ec);
                disk_hit=std::move(s);
                return &*disk_hit;
            }catch(const exception& e){cerr<<"SSD cache read skipped: "<<e.what()<<"\n";}
        }
        return nullptr;
    }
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
        if(auto disk=from_disk(ids,mtp,hit?hit->tokens.size():0))return disk;
        if(hit){
            auto it=find_if(lru.begin(),lru.end(),[&](auto& item){return &item==hit;});
            lru.splice(lru.begin(),lru,it);
        }
        return hit;
    }
    void store(Snapshot entry){
        if(!server_options.cache)return;
        size_t size=entry.bytes();
        size_t budget=min<size_t>(2ULL<<30,mx::get_memory_limit()/16);
        if(server_options.official)budget=server_options.hot;
        if(server_options.write_through||size>budget)persist(entry);
        if(size>budget) return;
        bytes+=size;
        lru.push_front(std::move(entry));
        if(bytes<=budget && lru.size()<=server_options.blocks){
            root[lru.front().speculative].insert(lru.front());
            return;
        }
        while(bytes>budget || lru.size()>server_options.blocks){
            if(!server_options.write_through)persist(lru.back());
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
