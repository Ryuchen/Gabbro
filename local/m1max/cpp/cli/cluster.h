#pragma once
#include "args.h"
#include <mlx/distributed/distributed.h>
#include <mlx/distributed/ops.h>
#include <mlx/version.h>
#include <CommonCrypto/CommonDigest.h>
#include <future>
#include <sys/utsname.h>

namespace cli {
inline string hash_text(const string& s){
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(s.data(),CC_LONG(s.size()),hash);
    ostringstream out;
    for(auto byte:hash)out<<hex<<setw(2)<<setfill('0')<<int(byte);
    return out.str();
}
using Bytes=int64_t;
inline Bytes size_bytes(string s){
    s=trim(s);
    char* end=nullptr;
    auto d=strtold(s.c_str(),&end);
    auto unit=trim(end);
    for(auto& c:unit)c=toupper((unsigned char)c);
    if(unit.ends_with("IB"))unit.erase(unit.size()-2,1);
    if(unit.ends_with("B"))unit.pop_back();
    auto n=string("KMGT").find(unit);
    if(!unit.empty()&&(unit.size()!=1||n==string::npos))throw invalid_argument("Invalid size: "+s);
    if(!unit.empty())d*=1LL<<(10*(n+1));
    if(end==s.c_str()||!isfinite(d)||d<0||d>=double(INT64_MAX))throw invalid_argument("Invalid size: "+s);
    return Bytes(d);
}
inline Bytes ram(){
    uint64_t bytes=0;size_t len=sizeof bytes;
    if(sysctlbyname("hw.memsize",&bytes,&len,nullptr,0))throw runtime_error("Cannot detect system memory");
    return bytes;
}
inline Bytes working_set(){
    auto& device=mx::device_info(mx::Device(mx::Device::gpu));
    return device.contains("max_recommended_working_set_size")?std::get<size_t>(device.at("max_recommended_working_set_size")):mx::get_memory_limit();
}
inline size_t memory_ceiling(J memory){
    if(!flag(memory,"prefill_memory_guard",true))return 0;
    auto tier=value(memory,"memory_guard_tier","balanced");
    double total=ram(),gb=1ULL<<30;
    double reserve=clamp(.08*total,3*gb,8*gb);
    if(tier=="safe")reserve=clamp(.20*total,6*gb,16*gb);
    else if(tier=="aggressive")reserve=clamp(.02*total,1.5*gb,4*gb);
    else if(tier=="custom")return size_t(min(total,positive(value(memory,"memory_guard_custom_ceiling_gb"))*gb));
    else if(tier!="balanced")throw invalid_argument("Invalid memory guard tier");
    return size_t(max(1.,total-reserve));
}
inline void device_names(J item,set<string>& names){
    if(json_object_is_type(item,json_type_array)){
        for(size_t i=0;i<json_object_array_length(item);i++)device_names(json_object_array_get_idx(item,i),names);
    }else if(json_object_is_type(item,json_type_object)){
        json_object_object_foreach(item,k,v){
            if(string_view(k)=="device_name_key"&&json_object_is_type(v,json_type_string))names.insert(str(v));
            else device_names(v,names);
        }
    }
}
inline int cluster_status(const Arguments& a){
    char hostname[256]{};gethostname(hostname,sizeof hostname);
    char brand[256]{};size_t len=sizeof brand;
    sysctlbyname("machdep.cpu.brand_string",brand,&len,nullptr,0);
    auto peer=a.arg("route-to");
    string route,iface,gateway;
    if(a.has("route-to")){
        in6_addr addr{};
        bool v6=inet_pton(AF_INET6,peer.c_str(),&addr)==1;
        if(!v6&&inet_pton(AF_INET,peer.c_str(),&addr)!=1)throw Usage("Cluster status error: --route-to must be an IPv4 or IPv6 address");
        route=run({"/sbin/route","-n","get",v6?"-inet6":"-inet",peer},5,false);
        smatch m;
        if(regex_search(route,m,regex("interface: +([^[:space:]]+)")))iface=m[1];
        if(regex_search(route,m,regex("gateway: +([^[:space:]]+)")))gateway=m[1];
    }
    auto status=own(json_tokener_parse(R"({"protocol_version":"1.0","warnings":[],"transport":{"route":null,"rdma":{"devices":[],"addresses":{}},"thunderbolt":{"ports":[]}}})"));
    auto node=section(status.get(),"node"),transport=get(status.get(),"transport"),runtime=section(status.get(),"runtime");
    auto rdma=get(transport,"rdma"),tb=get(transport,"thunderbolt"),ports=get(tb,"ports"),warnings=get(status.get(),"warnings");
    auto warn=[&](string warning){json_object_array_add(warnings,json_object_new_string(warning.c_str()));};
    auto probe=[&](string tool,Strings args,double timeout=5.){
        auto path=which(tool);
        if(path.empty())for(auto dir:{"/usr/bin/","/usr/sbin/","/sbin/"}){
            if(access((dir+tool).c_str(),X_OK)==0){path=dir+tool;break;}
        }
        if(path.empty()){warn(tool+" unavailable");return string{};}
        args.insert(args.begin(),path);
        try{return run(args,timeout);}catch(const exception& e){warn(e.what());return string{};}
    };
    auto report=probe("rdma_ctl",{"status"});
    for(auto& c:report)c=tolower((unsigned char)c);
    string control=report.find("disabled")!=string::npos?"disabled":report.find("enabled")!=string::npos?"enabled":"unknown";
    put(rdma,"control_status",control);set_json(rdma,"enabled",control=="enabled"?"true":"false");
    bool routed=false,connected=false;
    for(auto& line:split(probe("ibv_devices",{}),'\n')){
        auto name=line.substr(0,line.find_first_of(" \t"));
        if(!name.starts_with("rdma_"))continue;
        auto device=name.substr(5);
        if(iface==device)routed=true;
        json_object_array_add(get(rdma,"devices"),json_object_new_string(name.c_str()));
        auto addr=probe("ipconfig",{"getifaddr",device});
        if(!addr.empty())put(get(rdma,"addresses"),name,addr);
    }
    if(!peer.empty()){
        auto info=section(transport,"route");
        put(info,"destination",peer);
        if(!iface.empty())put(info,"interface",iface);else json_object_object_add(info,"interface",nullptr);
        if(!gateway.empty())put(info,"gateway",gateway);else json_object_object_add(info,"gateway",nullptr);
        set_json(info,"uses_rdma_interface",routed?"true":"false");
        if(!routed&&!iface.empty())warn("Route to "+peer+" uses "+iface+", not an RDMA-capable interface.");
    }
    auto profile=probe("system_profiler",{"SPThunderboltDataType","-json"},15);
    Json report_json(json_tokener_parse(profile.c_str()),json_object_put);
    auto buses=get(report_json.get(),"SPThunderboltDataType");
    if(json_object_is_type(buses,json_type_array))for(size_t i=0;i<json_object_array_length(buses);i++){
        auto bus=json_object_array_get_idx(buses,i);
        if(!json_object_is_type(bus,json_type_object))continue;
        json_object_object_foreach(bus,k,v){
            if(!string_view(k).starts_with("receptacle_")||!json_object_is_type(v,json_type_object))continue;
            auto p=own(json_tokener_parse(R"({"peer_names":[],"receptacle_id":null,"speed":null})"));
            put(p.get(),"bus_name",value(bus,"_name","unknown"));
            if(get(v,"receptacle_id_key"))put(p.get(),"receptacle_id",value(v,"receptacle_id_key"));
            if(get(v,"current_speed_key"))put(p.get(),"speed",value(v,"current_speed_key"));
            auto state=value(v,"receptacle_status_key","unknown");put(p.get(),"status",state);
            set<string> names;device_names(v,names);
            for(auto& name:names)json_object_array_add(get(p.get(),"peer_names"),json_object_new_string(name.c_str()));
            bool linked=!names.empty()||(!state.empty()&&state!="unknown"&&state.find("no_devices_connected")==string::npos);
            connected|=linked;set_json(p.get(),"peer_connected",linked?"true":"false");
            json_object_array_add(ports,p.release());
        }
    }
    set_json(tb,"peer_connected",connected?"true":"false");
    auto state=control=="enabled"?(connected?"peer_linked_config_pending":"enabled_no_peer"):control=="disabled"?"disabled":"unavailable";
    put(transport,"state",state);
    char when[48]{};auto now=time(nullptr);tm utc{};gmtime_r(&now,&utc);strftime(when,sizeof when,"%Y-%m-%dT%H:%M:%S+00:00",&utc);
    put(status.get(),"collected_at",when);
    utsname info{};uname(&info);
    put(node,"platform",string(info.sysname)+"-"+info.release+"-"+info.machine);
    put(node,"hostname",hostname);put(node,"chip_name",brand);
    auto ws=working_set();
    set_json(node,"physical_memory_bytes",to_string(ram()));set_json(node,"recommended_working_set_bytes",to_string(ws));
    size_t admission=0;
    try{auto settings=read_object(default_base()/"settings.json");admission=memory_ceiling(get(settings.get(),"memory"));}catch(const exception& e){warn(e.what());}
    set_json(node,"admission_ceiling_bytes",to_string(admission));
    put(runtime,"omlx_version",native_version);put(runtime,"mlx_version",mx::version());
    for(auto field:{"python_version","python_executable","mlx_lm_version"})put(runtime,field,"");
    put(runtime,"macos_version",probe("sw_vers",{"-productVersion"}));
    if(a.has("json"))cout<<pretty(status.get())<<"\n";
    else{
        cout<<"oMLX cluster status\nNode:        "<<hostname<<"\nChip:        "<<brand<<"\nMLX:         "<<mx::version()
            <<"\nWorking set: "<<ws<<" bytes\nRDMA:        "<<control<<"\nThunderbolt: "<<json_object_array_length(ports)<<" ports\nTransport:   "<<state<<"\n"<<route<<"\n";
        for(size_t i=0;i<json_object_array_length(warnings);i++)cout<<"Warning:     "<<str(json_object_array_get_idx(warnings,i))<<"\n";
    }
    return 0;
}
inline string canonical_json(J data){
    if(json_object_is_type(data,json_type_object)){
        map<string,string> fields;
        json_object_object_foreach(data,k,v){fields[k]=canonical_json(v);}
        Strings result;for(auto& [key,v]:fields)result.push_back(json_quote(key)+":"+v);
        return "{"+join(result,",")+"}";
    }
    if(json_object_is_type(data,json_type_array)){
        Strings values;
        for(size_t i=0;i<json_object_array_length(data);i++)values.push_back(canonical_json(json_object_array_get_idx(data,i)));
        return "["+join(values,",")+"]";
    }
    return json_object_to_json_string_ext(data,JSON_C_TO_STRING_NOSLASHESCAPE);
}
struct Layout {
    string source;
    vector<Bytes> layers;
    Bytes fixed=0,count=0,kv=0,heads=1,kv_heads=0,activation=0;
    bool replicated=false;
    void read_shape(const fs::path& path){
        auto config=read_object(path/"config.json");
        auto text=config.get();
        for(string key:{"text_config","language_config","llm_config"})if(get(text,key)){text=get(text,key);break;}
        auto positive_int=[&](string key,int fallback=0){
            int x=num(text,key);return x>0&&x<=1000000?x:fallback;
        };
        auto hidden=positive_int("hidden_size");
        activation=hidden*2;
        heads=positive_int("num_attention_heads",1);
        kv_heads=positive_int("num_key_value_heads");
        auto width=positive_int("head_dim",hidden%heads?0:hidden/heads);
        auto latent=positive_int("kv_lora_rank");
        replicated=latent>0;
        if(latent)kv=2*(latent+positive_int("qk_rope_head_dim"));
        else if(width<=4096&&num(text,"num_attention_heads")>0)kv=4*width*(kv_heads?kv_heads:heads);
        auto total=positive_int("num_hidden_layers");
        auto full=total;
        auto kinds=get(text,"layer_types");
        if(json_object_is_type(kinds,json_type_array)){
            total=int(json_object_array_length(kinds));full=0;
            for(int i=0;i<total;i++)if(str(json_object_array_get_idx(kinds,i))!="linear_attention")full++;
        }else if(int interval=positive_int("full_attention_interval");interval>1)full=total/interval;
        if(full>0&&full<total)kv=(kv*full+total-1)/total;
    }
    Json json()const{
        auto obj=own(json_object_new_object()),arr=own(json_object_new_array());
        for(auto n:layers)json_object_array_add(arr.get(),json_object_new_int64(n));
        put(obj.get(),"source",source);
        set_json(obj.get(),"activation_bytes_per_token",to_string(activation));
        set_json(obj.get(),"tensor_parallel_heads",to_string(heads));
        set_json(obj.get(),"tensor_parallel_kv_heads",to_string(kv_heads));
        set_json(obj.get(),"tensor_parallel_divisors","[]");
        set_json(obj.get(),"supports_tensor_parallel","false");
        set_json(obj.get(),"supports_pipeline","false");
        set_json(obj.get(),"kv_bytes_per_token_per_layer",to_string(kv));
        set_json(obj.get(),"kv_replicated_across_tp",replicated?"true":"false");
        set_json(obj.get(),"tensor_count",to_string(count));
        set_json(obj.get(),"layer_count",to_string(layers.size()));
        set_json(obj.get(),"fixed_weight_bytes",to_string(fixed));
        set_json(obj.get(),"total_weight_bytes",to_string(accumulate(layers.begin(),layers.end(),fixed)));
        json_object_object_add(obj.get(),"layer_weight_bytes",arr.release());
        return obj;
    }
    void inspect(const fs::path& path){
        source=fs::canonical(path).string();read_shape(path);
        set<string> files;
        auto idx=read_object(path/"model.safetensors.index.json");
        if(auto weights=get(idx.get(),"weight_map")){
            if(!json_object_is_type(weights,json_type_object))throw invalid_argument("Invalid weight_map");
            json_object_object_foreach(weights,key,item){(void)key;files.insert(str(item));}
        }else for(auto& e:fs::directory_iterator(path))if(e.path().extension()==".safetensors")files.insert(e.path().filename().string());
        regex pattern(R"((?:^|\.)(?:layers|blocks|h)\.([0-9]+)\.)");
        set<string> seen;
        for(auto& name:files){
            if(name!=fs::path(name).filename()||!name.ends_with(".safetensors"))throw invalid_argument("Invalid shard filename");
            auto file=path/name;
            ifstream input(file,ios::binary);
            uint64_t len=0;
            if(!input.read((char*)&len,8)||!len||len>100*1024*1024||fs::file_size(file)<8+len)throw invalid_argument("Invalid shard: "+name);
            string raw(len,' ');
            if(!input.read(raw.data(),len))throw invalid_argument("Incomplete safetensors header");
            auto header=own(json_tokener_parse(raw.c_str()));
            if(!json_object_is_type(header.get(),json_type_object))throw invalid_argument("Invalid safetensors object");
            auto limit=fs::file_size(file)-len-8;
            json_object_object_foreach(header.get(),key,entry){
                if(string_view(key)=="__metadata__")continue;
                if(!seen.insert(key).second)throw invalid_argument("Duplicate tensor");
                auto offsets=get(entry,"data_offsets");
                if(!json_object_is_type(offsets,json_type_array)||json_object_array_length(offsets)!=2)throw invalid_argument("Missing data_offsets");
                auto lo=json_object_get_int64(json_object_array_get_idx(offsets,0)),hi=json_object_get_int64(json_object_array_get_idx(offsets,1));
                if(lo<0||hi<lo||uint64_t(hi)>limit)throw invalid_argument("Invalid tensor offsets");
                cmatch match;
                if(regex_search(key,match,pattern)&&string_view(key).find("vision")==string_view::npos&&string_view(key).find("visual")==string_view::npos){
                    size_t i=stoul(match[1]);
                    if(i>=2048)throw invalid_argument("Layer index out of bounds");
                    if(i>=layers.size())layers.resize(i+1);
                    layers[i]+=hi-lo;
                }else fixed+=hi-lo;
                count++;
            }
        }
        if(layers.empty()||find(layers.begin(),layers.end(),0)!=layers.end())throw invalid_argument("Model has missing layers");
    }
};
inline int plan(Arguments a){
    Layout m;
    string holder;
    if(a.has("model-size")){
        auto bytes=size_bytes(a.arg("model-size"));
        auto n=number(a.arg("layers","80"));
        if(!bytes||n>2048)throw Usage("Invalid model size or layer count");
        m.source="synthetic";m.layers.resize(n,bytes/n);
        for(int i=0;i<bytes%n;i++)m.layers[i]++;
    }else{
        try{m.inspect(expand(a.arg("model")));}
        catch(const exception&){
            if(!a.has("peer"))throw;
            auto path=a.arg("model");
            if(!regex_match(path,regex("[[:alnum:]_./~+@-]+")))throw Usage("Invalid remote model path");
            for(auto& host:a.params["--peer"]){
                if(!regex_match(host,regex("[[:alnum:]_][[:alnum:]_.@:-]*")))throw Usage("Invalid SSH host");
                auto raw=run({"ssh","-o","BatchMode=yes","-o","ConnectTimeout=5","--",host,"omlx","cluster","plan","--model",path,"--node","measurement=1024TB","--json"},30,false);
                if(raw.empty())continue;
                auto obj=own(json_tokener_parse(raw.c_str()));
                auto model=get(obj.get(),"model"),layers=get(model,"layer_weight_bytes");
                if(!json_object_is_type(layers,json_type_array)||!json_object_array_length(layers)||json_object_array_length(layers)>2048)continue;
                m={};m.source=value(model,"source",path);m.count=num(model,"tensor_count");
                m.kv=num(model,"kv_bytes_per_token_per_layer");m.activation=num(model,"activation_bytes_per_token");
                m.heads=num(model,"tensor_parallel_heads");m.kv_heads=num(model,"tensor_parallel_kv_heads");m.replicated=flag(model,"kv_replicated_across_tp");
                m.fixed=json_object_get_int64(get(model,"fixed_weight_bytes"));
                for(size_t i=0;i<json_object_array_length(layers);i++)m.layers.push_back(json_object_get_int64(json_object_array_get_idx(layers,i)));
                holder=host;break;
            }
            if(holder.empty())throw;
        }
    }
    auto reserve=size_bytes(a.arg("reserve","0"));
    vector<pair<string,Bytes>> nodes;
    set<string> ids;
    for(auto& arg:a.params["--node"]){
        auto eq=arg.rfind('=');
        auto id=trim(arg.substr(0,eq));
        if(eq==string::npos||id.empty()||!ids.insert(id).second)throw Usage("--node must use a unique NAME=SIZE");
        auto cap=size_bytes(arg.substr(eq+1));
        if(cap<=reserve)throw Usage("Node capacity must exceed reserve");
        nodes.emplace_back(id,cap);
    }
    if(nodes.empty()){char hostname[256]{};gethostname(hostname,sizeof hostname);nodes.emplace_back(hostname,working_set());}
    size_t n=m.layers.size();
    if(nodes.size()>n)throw Usage("Too many nodes for this model");
    vector<Bytes> sums(n+1);
    partial_sum(m.layers.begin(),m.layers.end(),sums.begin()+1);
    struct State{double peak=INFINITY,cost=0;vector<int> cuts;};
    vector<State> dp(n+1);
    dp[0]={0,0,{0}};
    constexpr Bytes context=8192;
    // MLX assigns the first layers to the highest pipeline rank.
    for(auto node=nodes.rbegin();node!=nodes.rend();++node){
        auto& [id,capacity]=*node;
        vector<State> next(n+1);
        for(size_t i=0;i<n;i++)if(isfinite(dp[i].peak)){
            for(size_t j=i+1;j<=n;j++){
                auto used=m.fixed+sums[j]-sums[i]+Bytes(j-i)*context*m.kv;
                if(used>capacity-reserve)break;
                double ratio=double(used+reserve)/capacity,peak=max(dp[i].peak,ratio),cost=dp[i].cost+ratio*ratio;
                auto& dest=next[j];
                if(tie(peak,cost)<tie(dest.peak,dest.cost)){dest={peak,cost,dp[i].cuts};dest.cuts.push_back(int(j));}
            }
        }
        dp=std::move(next);
    }
    if(!isfinite(dp[n].peak))throw Usage("No feasible contiguous layer partition fits the node budgets");
    auto result=own(json_tokener_parse(R"({"plan_version":1,"strategy":"unequal_contiguous_pipeline","optimization":"memory","workload_profile":"balanced","tensor_parallel_size":1,"performance_profiles":[],"assignments":[]})"));
    auto model=m.json();json_object_object_add(result.get(),"model",model.release());
    Bytes capacity=0,total=m.fixed*nodes.size()+sums.back()+n*m.kv*context;
    auto identity=own(json_tokener_parse(R"({"context_tokens":8192,"optimization":"memory","workload_profile":"balanced","microbatch_size":1,"performance_profiles":[],"assignments":[]})"));
    json_object_object_add(identity.get(),"model",json_object_get(get(result.get(),"model")));
    Bytes max_context=INT64_MAX;
    auto& cuts=dp[n].cuts;
    ostringstream lines;lines<<fixed<<setprecision(2);
    constexpr double gib=1073741824.;
    for(size_t i=0;i<nodes.size();i++){
        auto [id,cap]=nodes[i];capacity+=cap;
        size_t index=nodes.size()-i-1;
        auto start=cuts[index],end=cuts[index+1];
        Bytes per_token=m.kv*(end-start),kv=per_token*context;
        Bytes size=sums[end]-sums[start],weight=size+m.fixed+kv;
        Bytes possible=per_token?(cap-reserve-weight+kv)/per_token:0;
        max_context=min(max_context,possible);
        auto part=own(json_tokener_parse(R"({"manual_memory_limit":false,"role":"","memory_guard_tier":"balanced"})"));
        put(part.get(),"node_id",id);
        for(auto [key,v]:map<string,Bytes>{{"rank",Bytes(i)},{"start_layer",start},{"end_layer",end},{"capacity_bytes",cap},{"reserve_bytes",reserve}})
            set_json(part.get(),key.c_str(),to_string(v));
        auto hash_item=own(json_tokener_parse(dump(part.get()).c_str()));
        set_json(hash_item.get(),"target_weight_bytes","0");
        json_object_array_add(get(identity.get(),"assignments"),hash_item.release());
        for(auto [key,v]:map<string,Bytes>{{"layer_count",end-start},{"layer_weight_bytes",size},{"fixed_weight_bytes",m.fixed},
            {"planned_weight_bytes",weight},{"headroom_bytes",cap-reserve-weight},{"kv_cache_bytes",kv},{"kv_bytes_per_token",per_token},
            {"max_context_tokens",possible},{"tensor_parallel_rank",0},{"tensor_parallel_size",1},{"sharded_weight_bytes",0},{"ssd_weight_bytes",0}})
            set_json(part.get(),key.c_str(),to_string(v));
        json_object_object_add(part.get(),"utilization",json_object_new_double(double(weight+reserve)/cap));
        json_object_array_add(get(result.get(),"assignments"),part.release());
        lines<<"Rank "<<i<<":       "<<id<<" layers ["<<start<<", "<<end<<") ("<<end-start<<" layers, "<<(weight-kv)/gib<<" GB weights, "<<(cap-reserve-weight)/gib<<" GB headroom)\n";
    }
    auto cluster=section(result.get(),"cluster");
    set_json(cluster,"capacity_bytes",to_string(capacity));set_json(cluster,"reserve_bytes",to_string(reserve*nodes.size()));
    set_json(cluster,"resident_weight_bytes",to_string(total));set_json(cluster,"kv_cache_bytes",to_string(n*m.kv*context));
    set_json(cluster,"target_context_tokens",to_string(context));set_json(cluster,"max_context_tokens",to_string(max_context));
    set_json(result.get(),"pipeline_stages",to_string(nodes.size()));
    auto digest=hash_text(canonical_json(identity.get()));put(result.get(),"plan_hash",digest);
    if(a.has("json"))cout<<pretty(result.get())<<"\n";
    else{
        cout<<fixed<<setprecision(2)<<"oMLX unequal pipeline plan\nPlan:        "<<digest.substr(0,16)<<"\nModel:       "<<(sums.back()+m.fixed)/gib
            <<" GB weights / "<<n<<" layers\nCluster:     "<<capacity/gib<<" GB capacity / "<<total/gib<<" GB resident weights\n"<<lines.str();
        if(!holder.empty())cout<<"Measured:    "<<holder<<" (the node holding the model)\n";
    }
    return 0;
}
}
