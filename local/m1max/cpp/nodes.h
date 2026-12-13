#pragma once
#include "maintenance.h"
#include "integrations.h"

// Multiple loopback workers can share one physical memory budget. Never add
// their RAM together or treat a probed process as a paired, trusted device.
struct NativeNodes {
    struct Probes {
        mutex guard;
        map<int,pair<time_t,string>> verified;
        int failures=0;
        time_t last=0;
    };
    shared_ptr<Probes> probes=make_shared<Probes>();
    static string identity(NativeState& state){
        auto id=text_field(state.data.get(),"native_node_id");
        if(id.empty()){
            id=uid();
            auto next=copy_json(state.data.get());
            set_json(next.get(),"native_node_id",json_quote(id));
            state.commit(std::move(next));
        }
        return id;
    }
    static string node(string id,int port,string version,bool local){
        return "{\"node_id\":"+json_quote(id)+",\"version\":"+json_quote(version)+
            ",\"friendly_name\":"+json_quote("oMLX Native "+to_string(port))+
            ",\"cluster_name\":\"loopback\",\"http_port\":"+to_string(port)+
            ",\"addrs\":[{\"ip\":\"127.0.0.1\",\"family\":\"ipv4\"}],\"last_seen\":"+to_string(time(nullptr))+
            ",\"state\":\"discovered\",\"link\":\"loopback\",\"paired\":"+(local?"true":"false")+
            ",\"caps\":"+(local?device_info_json():"{}")+"}";
    }
    static string verify(const shared_ptr<Probes>& cache,int port){
        string peer;
        try{
            Remote reply(loopback(port)+"/api/cluster/node_id");
            auto doc=own(json_tokener_parse(reply.body.c_str()));
            if(reply.status==200 && json_object_is_type(doc.get(),json_type_object)){
                auto id=text_field(doc.get(),"node_id"),ver=text_field(doc.get(),"version");
                if(component(id) && component(ver)) peer=node(id,port,ver,false);
            }
        }catch(const exception&){}
        lock_guard lock(cache->guard);
        cache->last=time(nullptr);
        if(peer.empty()){cache->failures++;cache->verified.erase(port);}
        else cache->verified[port]={cache->last,peer};
        return "{\"ok\":true,\"ip\":\"127.0.0.1\",\"port\":"+to_string(port)+
            ",\"verified\":"+(peer.empty()?"false":"true")+",\"peer\":"+(peer.empty()?"null":peer)+"}";
    }
    static string inventory(const Registry& models,const string& id){
        vector<pair<uint64_t,string>> rows;
        for(auto& [name,path]:models.paths){
            uint64_t size=0;
            for(auto& entry:fs::directory_iterator(path))
                if(entry.is_regular_file() && entry.path().extension()==".safetensors") size+=entry.file_size();
            auto location="{\"node_id\":"+json_quote(id)+",\"ssh\":\"127.0.0.1\",\"model_path\":"+json_quote(path)+
                ",\"estimated_size\":"+to_string(size)+",\"python_executable\":null}";
            rows.emplace_back(size,"{\"id\":"+json_quote(name)+",\"model_key\":"+json_quote(name)+",\"display_name\":"+json_quote(name)+
                ",\"model_path\":"+json_quote(path)+",\"model_source\":\"127.0.0.1\",\"source_node_id\":"+json_quote(id)+
                ",\"estimated_size\":"+to_string(size)+",\"location_count\":1,\"locations\":["+location+
                "],\"is_loading\":false,\"loaded\":"+(models.active==name?"true":"false")+"}");
        }
        sort(rows.rbegin(),rows.rend());
        string data;
        for(auto& row:rows) data+=(data.empty()?"":",")+row.second;
        return "{\"models\":["+data+"],\"model_count\":"+to_string(rows.size())+",\"errors\":[],\"nodes\":[{\"node_id\":"+
            json_quote(id)+",\"ssh\":\"127.0.0.1\",\"model_count\":"+to_string(rows.size())+"}]}";
    }
    bool route(Http& c,NativeState& state,Registry& models,Maintenance& jobs,shared_ptr<Http> incoming){
        auto& path=c.path;
        if(!path.starts_with("/api/cluster/") && !path.starts_with("/admin/api/cluster/")) return false;
        if(c.method=="GET" && path=="/api/cluster/node_id"){
            c.respond("{\"node_id\":"+json_quote(identity(state))+",\"version\":"+json_quote(native_version)+",\"cluster_name\":\"loopback\"}");
        }else if(c.method=="GET" && path=="/api/cluster/devices"){
            string peers;
            lock_guard lock(probes->guard);
            for(auto& [port,v]:probes->verified)
                if(time(nullptr)-v.first<=60) peers+=(peers.empty()?"":",")+v.second;
            c.respond("{\"paired\":[],\"multicast_ok\":false,\"mdns_available\":false,\"discovered\":["+peers+
                "],\"self\":"+node(identity(state),state.port,native_version,true)+"}");
        }else if(c.method=="GET" && path=="/api/cluster/discovery/health"){
            c.respond(R"({"multicast_rx_within_5s":false,"last_multicast_rx_at":null,"mdns_active":false,"transport":"disabled"})");
        }else if(c.method=="GET" && path=="/api/cluster/discovery/health/detail"){
            lock_guard lock(probes->guard);
            c.respond("{\"transport\":\"loopback\",\"manual_only\":true,\"configured_routes\":"+to_string(models.peers.size())+
                ",\"last_probe\":"+to_string(probes->last)+",\"probe_failures\":"+to_string(probes->failures)+"}");
        }else if(c.method=="POST" && path=="/api/cluster/devices/manual"){
            auto doc=c.parse();
            auto port=integer(doc.get(),"port",8000,1024,65535);
            if(text_field(doc.get(),"ip")!="127.0.0.1" ||
               none_of(models.peers.begin(),models.peers.end(),[&](auto& p){return p.second==port;}))
                throw invalid_argument("Select a loopback worker configured with --peer");
            jobs.submit(std::move(incoming),[cache=probes,port]{return verify(cache,port);});
        }else if(c.method=="GET" && path=="/admin/api/cluster/node-roles"){
            c.respond(R"({"default":"headless","roles":[
                {"key":"headless","label":"Headless","summary":"Dedicated server","detail":"Reserve 10% for caches and runtime.","reserve_fraction":0.1,"reserve_bytes":0},
                {"key":"workstation","label":"Workstation","summary":"Shared desktop","detail":"Reserve half the capacity or 32 GiB, leaving at least 1 GiB.","reserve_fraction":0.5,"reserve_bytes":34359738368}]})");
        }else if(c.method=="POST" && (path=="/admin/api/cluster/node-budgets" || path=="/admin/api/cluster/models")){
            auto doc=c.parse();
            auto hosts=get(doc.get(),"hosts");
            if(!json_object_is_type(hosts,json_type_array) || length(hosts)!=1)
                throw invalid_argument("Native planning supports one local Mac");
            auto host=element(hosts,0);
            auto ssh=text_field(host,"ssh"),id=text_field(host,"node_id");
            if(id.empty() || id.size()>128 || (ssh!="localhost" && ssh!="127.0.0.1" && ssh!="::1"))
                throw invalid_argument("Expected the local Mac");
            if(path.ends_with("/models")) c.respond(inventory(models,id));
            else{
                auto role=text_field(get(doc.get(),"roles"),id,"headless");
                if(role!="headless" && role!="workstation") throw invalid_argument("Invalid node role");
                constexpr int64_t gb=1LL<<30;
                int64_t capacity=mx::get_memory_limit();
                if(capacity<=0) throw runtime_error("Metal memory limit unavailable");
                auto reserve=role=="workstation"?max(32*gb,capacity/2):capacity/10;
                reserve=min(reserve,max<int64_t>(0,capacity-gb));
                c.respond("{\"nodes\":[{\"node_id\":"+json_quote(id)+",\"ssh\":"+json_quote(ssh)+",\"role\":"+json_quote(role)+
                    ",\"capacity_bytes\":"+to_string(capacity)+",\"reserve_bytes\":"+to_string(reserve)+
                    ",\"usable_bytes\":"+to_string(capacity-reserve)+",\"capacity_source\":\"mlx_memory_limit\",\"summary\":\"Local Metal memory budget\"}]}");
            }
        }else return false;
        return true;
    }
};
