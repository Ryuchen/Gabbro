#pragma once
#include "args.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>
#include "../desktop.h"
#include "../integrations.h"
#include "yaml.h"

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
inline string bracket(string host){return host.find(':')==string::npos?host:"["+host+"]";}
inline bool loopback(const string& host){
    if(host=="localhost")return true;
    in_addr v4{};
    in6_addr v6{};
    if(inet_pton(AF_INET,host.c_str(),&v4)==1)return (ntohl(v4.s_addr)>>24)==127;
    auto zone=host.find("%");
    if(inet_pton(AF_INET6,host.substr(0,zone).c_str(),&v6)!=1 ||
       (zone!=string::npos && (!IN6_IS_ADDR_LINKLOCAL(&v6) || zone+1==host.size())))throw invalid_argument("Invalid bind host: "+host);
    return IN6_IS_ADDR_LOOPBACK(&v6)||(IN6_IS_ADDR_V4MAPPED(&v6)&&v6.s6_addr[12]==127);
}
inline int listen_on(string host,int port,bool optional){
    if(host=="localhost")host="127.0.0.1";
    addrinfo hints{},*address=nullptr;
    hints.ai_flags=AI_NUMERICHOST|AI_NUMERICSERV;
    hints.ai_socktype=SOCK_STREAM;
    if(getaddrinfo(host.c_str(),to_string(port).c_str(),&hints,&address))throw invalid_argument("Invalid host: "+host);
    unique_ptr<addrinfo,decltype(&freeaddrinfo)> hold(address,freeaddrinfo);
    int fd=socket(address->ai_family,SOCK_STREAM,0);
    int yes=1;
    if(fd<0)throw runtime_error(strerror(errno));
    setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof yes);
    if(address->ai_family==AF_INET6)setsockopt(fd,IPPROTO_IPV6,IPV6_V6ONLY,&yes,sizeof yes);
    if(::bind(fd,address->ai_addr,address->ai_addrlen)||listen(fd,128)){
        int err=errno;close(fd);
        if(optional&&err==EADDRNOTAVAIL){cerr<<"Warning: skipping "<<host<<", it is not assigned to any local interface\n";return -1;}
        throw runtime_error("Port "+to_string(port)+" on "+host+": "+strerror(err));
    }
    return fd;
}
inline void set_paths(J model,const string& paths){
    auto dirs=split(paths);
    if(dirs.empty())throw invalid_argument("Empty model directory");
    auto list=own(json_object_new_array());
    for(auto& dir:dirs)json_object_array_add(list.get(),json_object_new_string(dir.c_str()));
    json_object_object_add(model,"model_dirs",list.release());
    put(model,"model_dir",dirs.front());
}
inline void apply(J root,const string& name,string x){
    string group="server",key=name;
    replace(key.begin(),key.end(),'-','_');
    bool boolean=false;
    if(name=="model-dir"){set_paths(section(root,"model"),x);return;}
    if(name=="memory-guard"||name=="memory-guard-gb"){
        auto memory=section(root,"memory");
        set_json(memory,"prefill_memory_guard",x=="off"?"false":"true");
        if(x!="off")put(memory,"memory_guard_tier",name=="memory-guard"?x:"custom");
        if(name=="memory-guard-gb")json_object_object_add(memory,"memory_guard_custom_ceiling_gb",json_object_new_double(positive(x)));
        return;
    }
    if(name=="max-concurrent-requests"||name=="embedding-batch-size")group="scheduler";
    else if(name=="api-key")group="auth";
    else if(name=="ca-bundle"||name.ends_with("-proxy"))group="network";
    else if(name=="hf-endpoint"||name=="ms-endpoint"){group=name.starts_with("hf")?"huggingface":"modelscope";key="endpoint";}
    else if(name=="hf-cache"||name=="no-hf-cache"){group="huggingface";key="hf_cache_enabled";boolean=true;if(name=="no-hf-cache")x="false";}
    else if(name=="mcp-config"){group="mcp";key="config_path";}
    else if(name.starts_with("tls-")){
        group="tls";key=key.substr(4);
        if(key!="port"){key+="_file";x=expand(x).string();set_json(section(root,group),"enabled","true");}
    }else if(name.find("cache")!=string::npos){
        group="cache";
        if(key.starts_with("paged_"))key.erase(0,6);
        if(key=="ssd_cache_dir"&&name.starts_with("paged-"))set_json(section(root,group),"enabled","true");
        if(key=="cache_enabled"||key=="no_cache"){if(key=="no_cache")x="false";key="enabled";}
        boolean=key=="enabled"||key=="hot_cache_write_through"||key=="hot_cache_only";
    }
    auto target=section(root,group);
    if(boolean){
        for(auto& c:x)c=tolower((unsigned char)c);
        set_json(target,key.c_str(),x=="true"||x=="yes"||x=="on"||x=="1"?"true":"false");
    }else if(key=="port"||key=="max_image_side_length"||key=="initial_cache_blocks"||group=="scheduler")
        set_json(target,key.c_str(),to_string(number(x)));
    else put(target,key,x);
}
inline void apply_env(J root){
    for(string name:{"host","port","log-level","max-audio-upload-size","max-image-upload-size","max-image-side-length",
        "model-dir","max-concurrent-requests","embedding-batch-size","cache-enabled","ssd-cache-dir","ssd-cache-max-size",
        "hot-cache-only","hot-cache-write-through","initial-cache-blocks","api-key","mcp-config","hf-endpoint","hf-cache-enabled",
        "ms-endpoint","http-proxy","https-proxy","no-proxy","ca-bundle"}){
        string key=name;
        for(auto& c:key)c=c=='-'?'_':toupper((unsigned char)c);
        auto x=env("OMLX_"+key);
        if(!x.empty()){
            try{apply(root,name=="hf-cache-enabled"?"hf-cache":name,x);}
            catch(const Usage&){cerr<<"Ignoring invalid OMLX_"<<key<<"\n";}
        }
    }
}
inline void discover_hub(map<string,string>& extra){
    auto hub=expand(env("HF_HUB_CACHE",env("HF_HOME","~/.cache/huggingface")+"/hub"));
    if(!fs::is_directory(hub))return;
    for(auto& entry:fs::directory_iterator(hub,fs::directory_options::skip_permission_denied)){
        auto name=entry.path().filename().string();
        if(!name.starts_with("models--"))continue;
        auto id=name.substr(name.rfind("--")+2);
        if(id.empty()||id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=string::npos)continue;
        string revision;
        ifstream(entry.path()/"refs/main")>>revision;
        if(revision.empty()||revision.find_first_not_of("0123456789abcdefABCDEF")!=string::npos)continue;
        auto path=entry.path()/"snapshots"/revision;
        if(!fs::is_regular_file(path/"config.json"))continue;
        auto doc=own(json_object_from_file((path/"config.json").c_str()));
        if(!value(doc.get(),"model_type").starts_with("qwen"))continue;
        for(auto& file:fs::directory_iterator(path))if(file.path().extension()==".safetensors"){extra.emplace(id,path.string());break;}
    }
}
struct Listeners {
    unique_ptr<SSL_CTX,decltype(&SSL_CTX_free)> tls{nullptr,SSL_CTX_free};
    vector<pair<int,SSL_CTX*>> sockets;
    ~Listeners(){for(auto [fd,ctx]:sockets)close(fd);}
    void add(const Strings& hosts,int port,SSL_CTX* ctx=nullptr){
        if(port<1||port>65535)throw invalid_argument("Invalid port");
        for(auto& host:hosts){
            int fd=listen_on(host,port,&host!=&hosts.front());
            if(fd<0)continue;
            sockets.emplace_back(fd,ctx);
            cerr<<"Binding server at "<<(ctx?"https":"http")<<"://"<<bracket(host)<<":"<<port<<"\n";
        }
    }
    void configure(const Arguments& a,Integrations& links,int& port,map<string,string>& extra){
        auto& opt=server_options;
        opt.official=true;
        opt.base=a.has("base-path")?expand(a.arg("base-path")):default_base();
        opt.state_root=managed_store(opt.base)?opt.base:opt.base/"native";
        auto path=opt.base/"settings.json";
        auto saved=read_object(path);
        auto active=own(json_tokener_parse(dump(saved.get()).c_str()));
        auto root=active.get();
        apply_env(root);
        bool save=false;
        for(auto& spec:options){
            auto name=spec.key.substr(2);
            if(!a.applies(spec)||!a.has(name)||name=="base-path"||name=="headless")continue;
            apply(root,name,a.arg(name));
            if(name!="api-key"){apply(saved.get(),name,a.arg(name));save=true;}
        }
        auto server=get(root,"server"),auth=get(root,"auth"),security=get(root,"tls"),model=get(root,"model");
        auto cache=get(root,"cache"),scheduler=get(root,"scheduler"),memory=get(root,"memory"),network=get(root,"network");
        port=number(value(server,"port","8000"));
        links.key=value(auth,"api_key");
        auto hosts=split(value(server,"host","127.0.0.1"));
        if(hosts.empty())throw invalid_argument("Invalid server host");
        for(auto& host:hosts)if(!loopback(host))opt.external=true;
        opt.public_inference=flag(auth,"allow_unauthenticated_inference",false);
        if(opt.external&&(trim(links.key).empty()||flag(auth,"skip_api_key_verification"))){
            if(a.has("host")||!env("OMLX_HOST").empty())throw invalid_argument("An API key is required when binding to a non-loopback host. Enable API key verification.");
            hosts={"127.0.0.1"};opt.external=false;
            put(section(saved.get(),"server"),"host",hosts.front());save=true;
            cerr<<"Saved host restricted to loopback because network access requires authentication\n";
        }
        opt.log=value(server,"log_level","info");
        if(!regex_match(opt.log,regex("trace|debug|info|warning|error")))throw invalid_argument("Invalid log level");
        opt.file_logging=flag(get(root,"logging"),"save_to_disk",true);
        opt.headless=a.has("headless")||env("OMLX_HEADLESS")=="1";
        opt.keepalive=value(server,"sse_keepalive_mode","chunk");
        if(!regex_match(opt.keepalive,regex("chunk|comment|off")))throw invalid_argument("Invalid SSE keepalive mode");
        opt.audio=size_bytes(value(server,"max_audio_upload_size","100MB"));
        opt.image=size_bytes(value(server,"max_image_upload_size","50MB"));
        opt.body=min<size_t>(INT_MAX,max({opt.audio,opt.image,size_t(size_bytes(value(server,"max_request_body_size","100MB")))}));
        auto integer_setting=[](J obj,string key,int fallback,int minimum=1){
            auto v=number(value(obj,key,to_string(fallback)));
            if(v<minimum)throw invalid_argument("Invalid "+key+": "+to_string(v));
            return v;
        };
        if(!opt.audio||!opt.image)throw invalid_argument("Upload size must be positive");
        opt.side=integer_setting(server,"max_image_side_length",2048,0);
        opt.requests=integer_setting(scheduler,"max_concurrent_requests",8);
        opt.embeddings=integer_setting(scheduler,"embedding_batch_size",32);
        opt.guard=memory_ceiling(memory);
        opt.cache=flag(cache,"enabled",true);
        opt.hot=size_bytes(value(cache,"hot_cache_max_size","0"));
        opt.blocks=integer_setting(cache,"initial_cache_blocks",256);
        opt.write_through=flag(cache,"hot_cache_write_through");
        auto limit=value(cache,"ssd_cache_max_size","auto");
        if(limit!="auto"&&!(opt.disk=size_bytes(limit)))throw invalid_argument("Invalid SSD cache limit");
        opt.ssd=expand(value(cache,"ssd_cache_dir",(opt.base/"cache").string()))/"native-v1";
        opt.hf=value(get(root,"huggingface"),"endpoint",opt.hf);
        opt.ms=value(get(root,"modelscope"),"endpoint",opt.ms);
        for(auto url:{&opt.hf,&opt.ms}){
            while(url->ends_with("/"))url->pop_back();
            if(!url->starts_with("https://")&&!url->starts_with("http://"))throw invalid_argument("Invalid provider URL");
        }
        for(string name:{"http_proxy","https_proxy","no_proxy"}){
            auto proxy=value(network,name);
            if(proxy.empty())continue;
            setenv(name.c_str(),proxy.c_str(),1);
            for(auto& c:name)c=toupper((unsigned char)c);
            setenv(name.c_str(),proxy.c_str(),1);
        }
        opt.ca=value(network,"ca_bundle");
        if(!opt.ca.empty()){
            opt.ca=expand(opt.ca).string();
            if(!fs::is_regular_file(opt.ca))throw invalid_argument("Invalid CA bundle");
            setenv("SSL_CERT_FILE",opt.ca.c_str(),1);
        }
        auto mcp=value(get(root,"mcp"),"config_path");
        if(!mcp.empty())load_mcp(expand(mcp),links);
        auto dirs=get(model,"model_dirs");
        if(dirs)for(size_t i=0;i<length(dirs);i++)opt.dirs.push_back(expand(str(element(dirs,i))).string());
        auto resources=self().parent_path();
        if(opt.dirs.empty()&&!get(model,"model_dir")&&(opt.base==resources/"home"/".gabbro"||managed_store(opt.base))){
            opt.dirs.push_back((resources/"models").string());
            string selected;
            if(getline(ifstream(resources/"default-model"),selected)&&!trim(selected).empty()){
                auto dir=expand(trim(selected));
                if(fs::is_regular_file(dir/"config.json"))extra.emplace(dir.filename().string(),dir.string());
            }
        }
        if(opt.dirs.empty())opt.dirs.push_back(expand(value(model,"model_dir",(opt.base/"models").string())).string());
        if(flag(get(root,"huggingface"),"hf_cache_enabled",true)){
            map<string,string> snapshots;
            discover_hub(snapshots);
            for(auto& [id,path]:snapshots){
                if(none_of(opt.dirs.begin(),opt.dirs.end(),[&](auto& dir){return fs::is_regular_file(fs::path(dir)/id/"config.json");}))
                    extra.emplace(id,path);
            }
        }
        auto secure=flag(security,"enabled");
        if(secure){
            int https=number(value(security,"port","8443"));
            if(port==https)throw invalid_argument("TLS port must differ from HTTP port");
            tls.reset(SSL_CTX_new(TLS_server_method()));
            if(!tls||!SSL_CTX_set_min_proto_version(tls.get(),TLS1_2_VERSION)||
               !SSL_CTX_use_certificate_chain_file(tls.get(),expand(value(security,"cert_file")).c_str())||
               !SSL_CTX_use_PrivateKey_file(tls.get(),expand(value(security,"key_file")).c_str(),SSL_FILETYPE_PEM)||
               !SSL_CTX_check_private_key(tls.get()))throw invalid_argument("Invalid TLS certificate or key");
            add(hosts,https,tls.get());
        }
        add(secure?Strings{"127.0.0.1"}:hosts,port);
        for(auto& dir:opt.dirs){
            error_code ec;fs::create_directories(dir,ec);
            if(ec)cerr<<"Skipping unavailable model directory "<<dir<<"\n";
        }
        if(opt.cache&&!flag(cache,"hot_cache_only")){
            fs::create_directories(opt.ssd);
            if(limit=="auto")opt.disk=fs::space(opt.ssd).available/2;
        }else opt.disk=0;
        if(opt.file_logging){
            auto logs=opt.base/"logs";
            fs::create_directories(logs);
            opt.log_file=logs/"server.log";
            ofstream file(opt.log_file,ios::app);
            if(!file)throw runtime_error("Unable to open log file");
            if(opt.log!="error"&&opt.log!="warning")file<<"Gabbro "<<native_version<<" listening on port "<<port<<"\n";
        }
        if(save){publish_config(path,pretty(saved.get())+"\n");cout<<"Saved CLI arguments to settings.json\n";}
        cout<<"Base path: "<<opt.base.string()<<"\nModel directories: "<<join(opt.dirs)<<endl;
    }
};
}
