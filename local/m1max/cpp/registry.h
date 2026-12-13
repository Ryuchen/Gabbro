#pragma once
#include "decode.h"
#include "tokenizer.h"
#include <map>

struct Engine {
    Tokenizer tokenizer;
    Weights weights;
    Prefix prefix;
    unique_ptr<DraftProjection> projection;
    Engine(const string& path,AneMode mode):tokenizer(path),weights(path){
        if(mode!=AneMode::off) projection=make_unique<DraftProjection>(weights,mode);
    }
    AneUsage usage() const {return projection?projection->usage:AneUsage{};}
};
struct Registry {
    map<string,string> paths;
    string primary,active;
    unique_ptr<Engine> current;
    int64_t requests=0,generated=0;
    AneMode mode;
    map<string,int> peers;
    explicit Registry(const string& primary_path,const map<string,string>& extra,AneMode mode,bool lazy):paths(extra),mode(mode){
        primary=filesystem::path(primary_path).lexically_normal().filename().string();
        if(primary.empty()) primary=filesystem::path(primary_path).parent_path().filename().string();
        if(!paths.emplace(primary,primary_path).second) throw invalid_argument("Duplicate model ID");
        for(auto& [id,path]:paths){
            if(id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=string::npos ||
               !filesystem::is_regular_file(path+"/config.json"))
                throw invalid_argument("Invalid registered model "+id);
        }
        if(!lazy) load(primary);
    }
    void unload(){
        current.reset();
        active.clear();
        mx::clear_cache();
    }
    Engine& load(const string& id){
        auto it=paths.find(id);
        if(it==paths.end()) throw invalid_argument("Model not registered");
        if(active!=id){
            unload();
            current=make_unique<Engine>(it->second,mode);
            active=id;
        }
        return *current;
    }
    string describe(const string& id) const {
        return "{\"id\":"+json_quote(id)+",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\",\"loaded\":"+
            (id==active?"true":"false")+",\"max_model_len\":16384}";
    }
    string list() const {
        string data;
        for(auto& [id,path]:paths) data+=(data.empty()?"":",")+describe(id);
        for(auto& [id,port]:peers) data+=","+describe(id);
        return "{\"object\":\"list\",\"data\":["+data+"]}";
    }
    bool route(Http& client){
        auto path=client.path;
        if(path.starts_with("/admin/api/models")) path="/v1/"+path.substr(11);
        if(path=="/admin/api/stats" || path=="/admin/api/server-info") path="/api/status";
        if(path=="/admin/api/cluster/runtime" && client.method=="GET"){
            string data;
            for(auto& [id,port]:peers) data+=(data.empty()?"":",")+string("{\"model\":")+json_quote(id)+",\"port\":"+to_string(port)+"}";
            client.respond("{\"mode\":\"loopback\",\"workers\":["+data+"]}");
            return true;
        }
        if(client.method=="GET"){
            if(path=="/health" || path=="/api/status"){
                client.respond(string("{\"status\":\"ok\",\"runtime\":\"C++/MLX\",\"ready\":")+
                    (current?"true":"false")+",\"active_model\":"+json_quote(active)+
                    ",\"requests\":"+to_string(requests)+",\"generated_tokens\":"+to_string(generated)+
                    ",\"ane_enabled\":"+(current && current->projection?"true":"false")+
                    ",\"ane_mode\":"+json_quote(mode==AneMode::off?"off":mode==AneMode::prompt?"prompt":"on")+
                    ",\"ane_relative_l2\":"+(current && current->projection?to_string(current->projection->relative_error):"null")+
                    ","+(current?current->usage():AneUsage{}).fields({})+
                    ",\"mlx_bytes\":"+to_string(mx::get_active_memory())+
                    ",\"cached_tokens\":"+to_string(current?current->prefix.tokens.size():0)+"}");
                return true;
            }
            if(path=="/v1/models" || path=="/v1/models/status"){
                client.respond(list());return true;
            }
        }
        if(path=="/api/ane" && client.method=="POST"){
            auto doc=client.parse();
            J value=get(doc.get(),"enabled");
            if(json_object_is_type(value,json_type_boolean)==0) throw invalid_argument("Expected enabled boolean");
            auto prompt=get(doc.get(),"prompt_only");
            if(prompt && !json_object_is_type(prompt,json_type_boolean)) throw invalid_argument("Invalid prompt_only");
            auto requested=!json_object_get_boolean(value)?AneMode::off:
                           json_object_get_boolean(prompt)?AneMode::prompt:AneMode::on;
            if(current && mode!=requested){
                if(requested==AneMode::off) current->projection.reset();
                else if(current->projection) current->projection->prompt_only=requested==AneMode::prompt;
                else current->projection=make_unique<DraftProjection>(current->weights,requested);
                current->prefix=Prefix{};
            }
            mode=requested;
            client.respond(mode!=AneMode::off?"{\"enabled\":true}":"{\"enabled\":false}");
            return true;
        }
        if(path=="/api/cache" && client.method=="DELETE"){
            if(current){
                current->prefix=Prefix{};
                fill(current->weights.hot.begin(),current->weights.hot.end(),Weights::HotRow{});
            }
            mx::clear_cache();
            client.respond("{\"cleared\":true}");return true;
        }
        if(!path.starts_with("/v1/models/")) return false;
        string name=path.substr(11);
        auto pos=name.find('/');
        string id=name.substr(0,pos);
        if(!paths.contains(id)){client.error("Unknown model","404 Not Found");return true;}
        if(pos==string::npos && client.method=="GET") client.respond(describe(id));
        else if(pos!=string::npos && client.method=="POST"){
            auto op=name.substr(pos+1);
            if(op=="load") load(id);
            else if(op=="unload"){if(id==active) unload();}
            else throw invalid_argument("Unknown model operation");
            client.respond(describe(id));
        }else client.error("Unknown model operation","404 Not Found");
        return true;
    }
};
