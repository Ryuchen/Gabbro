#pragma once
#include "model.h"
#include <list>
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
            return slots(*this,[](const string&,const optional<A>& v){return v?v->nbytes():0;});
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
        bool enabled=server_options.disk!=0;
        string identity;
        const string* sources[]={&model,&adapter};
        filesystem::path path;
        vector<filesystem::path> paths;
        auto begin_identity=[&]{expected_layers=count;identity=rattle::model::cache_identity+to_string(mode);};
        auto select_path=[&](unsigned i){path=*sources[i];return !path.empty();};
        auto append_path=[&]{identity+=filesystem::canonical(path).string();};
        auto collect_files=[&]{
            paths.clear();
            if(filesystem::is_directory(path)){
                for(auto& f:filesystem::directory_iterator(path))if(f.is_regular_file())paths.push_back(f.path());
            }else paths.push_back(path);
            sort(paths.begin(),paths.end());
            return paths.size();
        };
        auto append_name=[&](unsigned i){identity+=paths.at(i).filename().string();};
        auto append_size=[&](unsigned i){identity+=":"+to_string(filesystem::file_size(paths.at(i)));};
        auto append_time=[&](unsigned i){
            auto stamp=filesystem::last_write_time(paths.at(i)).time_since_epoch();
            identity+=":"+to_string(chrono::duration_cast<chrono::nanoseconds>(stamp).count());
        };
        auto seal_identity=[&]{cache_id=digest(identity);};
#include "rattle/prefix_identity.inc"
    }
    filesystem::path location(const vector<int>& ids,size_t n,bool mtp)const{
        string key;
        constexpr auto stride=sizeof(int);
        auto append_identity=[&]{key+=cache_id;};
        auto append_mode=[&](unsigned i){key+=rattle::model::cache_modes[i];};
        auto append_tokens=[&](size_t bytes){key.append(reinterpret_cast<const char*>(ids.data()),bytes);};
#include "rattle/prefix_key.inc"
        return server_options.ssd/(rattle::model::cache_prefix+digest(key)+rattle::model::cache_suffix);
    }
    static void prune(size_t incoming){
        auto limit=server_options.disk;
        size_t used=incoming;
        constexpr auto name_size=size(rattle::model::cache_prefix)+size(rattle::model::cache_suffix)-2+2*CC_SHA256_DIGEST_LENGTH;
        vector<pair<filesystem::file_time_type,filesystem::path>> files;
        for(auto& file:filesystem::directory_iterator(server_options.ssd)){
            auto name=file.path().filename().string();
            if(file.is_symlink()||!file.is_regular_file()||!name.starts_with(rattle::model::cache_prefix)||
               !name.ends_with(rattle::model::cache_suffix)||name.size()!=name_size)continue;
            used+=file.file_size();
            files.emplace_back(file.last_write_time(),file.path());
        }
        auto count=files.size();
        auto cache_usage=[&]{return used;};
        auto disk_limit=[&]{return limit;};
        auto order_files=[&]{sort(files.begin(),files.end());};
        auto remove_file=[&](unsigned i){
            auto& path=files[i].second;
            auto size=filesystem::file_size(path);
            return filesystem::remove(path)?size:0;
        };
#include "rattle/prefix_prune.inc"
    }
    template<class S,class F>static size_t slots(S& s,F visit){
        auto depth=s.layers.size(),tokens=s.tokens.size();
        constexpr auto stride=sizeof(int);
        constexpr auto& names=rattle::model::cache_slots;
        auto* layer=&s.draft;
        string name;
        size_t total=0;
        auto select_layer=[&](unsigned i){layer=&s.layers[i];name=to_string(i);};
        auto select_draft=[&](unsigned i){layer=&s.draft;name=names[i];};
        auto keys=[&](unsigned i){return visit(name+names[i],layer->keys);};
        auto values=[&](unsigned i){return visit(name+names[i],layer->values);};
        auto convolution=[&](unsigned i){return visit(name+names[i],layer->conv);};
        auto state=[&](unsigned i){return visit(name+names[i],layer->state);};
        auto index=[&](unsigned i){return visit(name+names[i],layer->index);};
        auto ple_slot=[&](unsigned i){return visit(names[i],s.ple);};
        auto hidden_slot=[&](unsigned i){return visit(names[i],s.hidden);};
        auto set_bytes=[&](size_t bytes){total=bytes;};
#include "rattle/snapshot_slots.inc"
        return total;
    }
    void persist(Snapshot& s){
        if(!rattle::rattle_snapshot_store(!cache_id.empty(),s.bytes(),server_options.disk,s.layers.size(),expected_layers))return;
        auto file=location(s.tokens,s.tokens.size(),s.speculative);
        auto tmp=file.string()+"."+to_string(getpid())+".tmp.safetensors";
        try{
            if(filesystem::exists(file))return;
            unordered_map<string,A> arrays;
            slots(s,[&](string key,optional<A>& v){if(v)arrays.emplace(key,*v);return 0;});
            safetensors::save(tmp,arrays,{{"key",file.filename().string()},{"layers",to_string(expected_layers)},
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
    static unsigned candidates(size_t length,size_t after,auto try_checkpoint){
#include "rattle/prefix_candidates.inc"
    }
    size_t disk_probe(const vector<int>& ids,bool mtp)const{
        if(cache_id.empty())return 0;
        return candidates(ids.size(),0,[&](size_t n){
            error_code ec;
            return filesystem::is_regular_file(location(ids,n,mtp),ec);
        });
    }
    void clear_hot(){
        bytes=0;lru.clear();disk_hit.reset();
        root[0]=Node{};root[1]=Node{};
    }
    Snapshot* from_disk(const vector<int>& ids,bool mtp,size_t after){
        disk_hit.reset();
        auto loaded=candidates(ids.size(),after,[&](size_t n){
            auto file=location(ids,n,mtp);
            try{
                if(!filesystem::is_regular_file(file)||filesystem::is_symlink(file)||filesystem::file_size(file)>server_options.disk)return false;
                safetensors::Reader reader(file.string(),O_NOFOLLOW);
                auto& meta=reader.metadata;
                Snapshot s;
                auto key_matches=[&]{return meta.at("key")==file.filename().string();};
                auto depth_matches=[&]{return meta.at("layers")==to_string(expected_layers);};
                auto read_state=[&]{
                    s.layers.resize(expected_layers);s.speculative=mtp;s.tokens.assign(ids.begin(),ids.begin()+n);
                    s.prev=stoi(meta.at("prev"));s.older=stoi(meta.at("older"));s.draft_offset=stoi(meta.at("offset"));
                };
                auto draft_position=[&]{return s.draft_offset;};
                auto load_tensors=[&]{
                    auto arrays=reader.load();
                    slots(s,[&](string key,optional<A>& v){if(arrays.contains(key))v=arrays.at(key);return 0;});
                };
                auto valid=[&]{
                    auto depth=s.layers.size();
                    bool hidden=s.hidden.has_value();
                    auto has_keys=[&](unsigned i){return s.layers[i].keys.has_value();};
                    auto has_values=[&](unsigned i){return s.layers[i].values.has_value();};
                    auto has_conv=[&](unsigned i){return s.layers[i].conv.has_value();};
                    auto has_state=[&](unsigned i){return s.layers[i].state.has_value();};
#include "rattle/snapshot_valid.inc"
                };
                auto restore=[&]{
#include "rattle/snapshot_restore.inc"
                };
                if(!restore())return false;
                error_code ec;filesystem::last_write_time(file,filesystem::file_time_type::clock::now(),ec);
                disk_hit=std::move(s);
                return true;
            }catch(const exception& e){cerr<<"SSD cache read skipped: "<<e.what()<<"\n";}
            return false;
        });
        return loaded?&*disk_hit:nullptr;
    }
    struct Node {
        vector<int> edge;
        unordered_map<int,unique_ptr<Node>> children;
        Snapshot* value=nullptr;
        void insert(Snapshot& entry){
            auto& ids=entry.tokens;
            size_t length=ids.size();
            Node* node=this;
            unique_ptr<Node>* child=nullptr;
            auto edge_length=[&](unsigned i){
                child=&node->children[ids[i]];
                return *child?(*child)->edge.size():0;
            };
            auto add_leaf=[&](unsigned i){
                auto leaf=make_unique<Node>();
                leaf->edge.assign(ids.begin()+i,ids.end());
                leaf->value=&entry;
                *child=std::move(leaf);
            };
            auto common_length=[&](unsigned i,unsigned limit){
                auto begin=(*child)->edge.begin();
                return mismatch(begin,begin+limit,ids.begin()+i).first-begin;
            };
            auto split_edge=[&](unsigned match){
                auto& label=(*child)->edge;
                auto parent=make_unique<Node>();
                parent->edge.assign(label.begin(),label.begin()+match);
                auto& tail=parent->children[label[match]];
                label.erase(label.begin(),label.begin()+match);
                tail=std::move(*child);
                *child=std::move(parent);
            };
            auto descend=[&]{node=child->get();};
            auto bind_snapshot=[&]{node->value=&entry;};
#include "rattle/prefix_insert.inc"
        }
        Snapshot* longest(const vector<int>& ids) const {
            auto node=this;
            Snapshot* hit=nullptr;
            size_t length=ids.size();
            auto child_length=[&](unsigned i) -> size_t {
                auto it=node->children.find(ids[i]);
                if(it==node->children.end()) return 0;
                node=it->second.get();
                return node->edge.size();
            };
            auto matches_edge=[&](unsigned i){
                return equal(node->edge.begin(),node->edge.end(),ids.begin()+i);
            };
            auto has_snapshot=[&]{return node->value!=nullptr;};
            auto remember_snapshot=[&]{hit=node->value;};
#include "rattle/prefix_walk.inc"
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
        auto length=ids.size(),matched=hit?hit->tokens.size():0;
        bool disk=!cache_id.empty();
        auto load_longer=[&](unsigned after){
            auto candidate=from_disk(ids,mtp,after);
            if(candidate) hit=candidate;
            return candidate!=nullptr;
        };
        auto touch_hot=[&]{
            auto it=find_if(lru.begin(),lru.end(),[&](auto& item){return &item==hit;});
            lru.splice(lru.begin(),lru,it);
        };
#include "rattle/prefix_lookup.inc"
        return hit;
    }
    void store(Snapshot entry){
        bool enabled=server_options.cache;
        bool write_through=server_options.write_through;
        auto snapshot_bytes=[&]{return entry.bytes();};
        auto prefix_budget=[]{return MemoryBudget::current().prefix_limit();};
        auto hot_bytes=[&]{return bytes;};
        auto block_count=[&]{return lru.size();};
        auto block_limit=[]{return server_options.blocks;};
        auto persist_new=[&]{persist(entry);};
        auto retain_new=[&](size_t total){
            lru.push_front(std::move(entry));
            bytes=total;
        };
        auto persist_oldest=[&]{persist(lru.back());};
        auto oldest_bytes=[&]{return lru.back().bytes();};
        auto drop_oldest=[&](size_t total){
            bytes=total;
            lru.pop_back();
        };
        auto index_new=[&]{root[lru.front().speculative].insert(lru.front());};
        auto item=lru.end();
        auto clear_index=[&]{
            root[0]=Node{};root[1]=Node{};
            item=lru.begin();
        };
        auto reindex_next=[&]{root[item->speculative].insert(*item);++item;};
#include "rattle/prefix_store.inc"
    }
    void save(const Session& s,const vector<int>& ids,const A& tail,bool mtp){
        Snapshot item;
        constexpr unsigned depth=Session::depth;
        item.layers.reserve(depth);
        auto transfer_layer=[&](unsigned i){item.layers.push_back(s.layers[i]);};
        auto transfer_history=[&]{item.prev=s.prev;item.older=s.older;item.ple=s.ple_state;};
        auto transfer_draft=[&]{item.draft=s.draft_cache;item.draft_offset=s.draft_offset;};
        auto transfer_position=[&]{item.tokens.assign(ids.begin(),ids.begin()+s.offset);};
#include "rattle/snapshot_transfer.inc"
        item.hidden=tail;item.speculative=mtp;
        store(std::move(item));
    }
    optional<A> restore(Session& s,const vector<int>& ids,bool mtp){
        auto hit=lookup(ids,mtp);
        if(!hit) return nullopt;
        constexpr unsigned depth=Session::depth;
        auto transfer_layer=[&](unsigned i){s.layers[i]=hit->layers.at(i);};
        auto transfer_history=[&]{s.prev=hit->prev;s.older=hit->older;s.ple_state=hit->ple;};
        auto transfer_draft=[&]{s.draft_cache=hit->draft;s.draft_offset=hit->draft_offset;};
        auto transfer_position=[&]{s.offset=int(hit->tokens.size());};
#include "rattle/snapshot_transfer.inc"
        return hit->hidden;
    }
};
