#pragma once
#include "staged_file.h"
#include "depot.h"
#include "registry.h"
#include <sys/sysctl.h>

inline Json copy_json(J value){
    J result=nullptr;
    if(json_object_deep_copy(value,&result,nullptr)) throw runtime_error("JSON copy failed");
    return own(result);
}
inline J object_at(J root,const string& name){
    if(!get(root,name)) json_object_object_add(root,name.c_str(),json_object_new_object());
    if(!json_object_is_type(get(root,name),json_type_object)) throw invalid_argument("Invalid settings object");
    return get(root,name);
}
inline void put(J target,const string& key,J value){
    json_object_object_add(target,key.c_str(),json_object_get(value));
}
inline string iso_now(){
    time_t now=time(nullptr);
    tm date;
    gmtime_r(&now,&date);
    char text[32];
    strftime(text,sizeof text,"%Y-%m-%dT%H:%M:%SZ",&date);
    return text;
}

struct NativeState {
    fs::path directory;
    Json data=own(json_object_new_object());
    map<string,time_t> sessions;
    string external_key;
    int port;
    explicit NativeState(const fs::path& path,int port,const string& key):directory(path),external_key(key),port(port){
        fs::create_directories(directory);
        if(fs::exists(directory/"settings.json"))
            data=own(json_object_from_file((directory/"settings.json").c_str()));
        if(!json_object_is_type(data.get(),json_type_object)) throw runtime_error("Cannot parse local settings");
        for(auto section:{"models","profiles","templates","global","subkeys"}) object_at(data.get(),section);
    }
    void commit(Json next){
        publish_config(directory/"settings.json",dump(next.get()));
        data=std::move(next);
    }
    string key() const {return external_key.empty()?text_field(data.get(),"api_key"):external_key;}
    bool is_admin(const Http& c) const {
        auto master=key();
        if(master.empty() || c.credential==master) return true;
        auto it=sessions.find(session_id(c));
        return it!=sessions.end() && it->second>time(nullptr);
    }
    static string session_id(const Http& c){
        constexpr string_view prefix="gabbro_session=";
        istringstream input(c.cookie);
        string part;
        while(getline(input,part,';')){
            auto start=part.find_first_not_of(' ');
            if(start!=string::npos && string_view(part).substr(start).starts_with(prefix)) return part.substr(start+prefix.size());
        }
        return "";
    }
    static void validate_key(const string& value){
        if(value.size()<4 || value.size()>1024 ||
           !all_of(value.begin(),value.end(),[](unsigned char c){return c>=33 && c<=126;}))
            throw invalid_argument("Expected printable ASCII key of 4 to 1024 characters");
    }
    void issue_session(Http& c,int lifetime){
        string id=uid()+uid();
        erase_if(sessions,[](auto& entry){return entry.second<=time(nullptr);});
        if(sessions.size()>=256) sessions.erase(sessions.begin());
        sessions[id]=time(nullptr)+(lifetime?lifetime:43200);
        c.set_cookie="Set-Cookie: gabbro_session="+id+"; Path=/; HttpOnly; SameSite=Strict"+
            (lifetime?"; Max-Age="+to_string(lifetime):"")+"\r\n";
    }
    deque<Clock::time_point> failed_redirects;
    bool auth(Http& c){
        auto master=key();
        if(c.method=="GET" && c.path=="/admin/auto-login"){
            auto target=c.params.contains("redirect")?c.params.at("redirect"):"/admin/dashboard";
            auto route=target.substr(0,target.find_first_of("?#"));
            if((route!="/admin" && route!="/admin/dashboard" && route!="/admin/chat") ||
               !all_of(target.begin(),target.end(),[](unsigned char ch){return ch>=33 && ch<127 && ch!='\\';}))
                throw invalid_argument("Invalid admin redirect");
            auto now=Clock::now();
            while(!failed_redirects.empty() && now-failed_redirects.front()>chrono::minutes(1))
                failed_redirects.pop_front();
            if(failed_redirects.size()>=10 || master.empty() || c.params["key"]!=master){
                if(failed_redirects.size()<10) failed_redirects.push_back(now);
                target="/admin";
            }else issue_session(c,86400);
            c.started=true;
            c.send_all("HTTP/1.1 302 Found\r\nLocation: "+target+"\r\n"+c.set_cookie+
                "Cache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            return true;
        }
        bool setup=c.path=="/admin/api/setup-api-key";
        if((setup || c.path=="/admin/api/login") && c.method=="POST"){
            auto doc=c.parse();
            auto candidate=str(get(doc.get(),"api_key"));
            if(setup){
                if(!master.empty()) throw invalid_argument("API key already configured");
                validate_key(candidate);
                if(candidate!=str(get(doc.get(),"api_key_confirm"))) throw invalid_argument("API keys do not match");
                auto next=copy_json(data.get());
                put(next.get(),"api_key",get(doc.get(),"api_key"));commit(std::move(next));
            }else if(master.empty() || candidate!=master){
                c.error("Invalid API key","401 Unauthorized");return true;
            }
            issue_session(c,flag(doc.get(),"remember")?2592000:0);
            c.respond("{\"success\":true}");return true;
        }
        if(c.path=="/admin/api/logout" && c.method=="POST"){
            sessions.erase(session_id(c));
            c.set_cookie="Set-Cookie: gabbro_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0\r\n";
            c.respond("{\"success\":true}");return true;
        }
        if(!is_admin(c)){
            bool inference=c.path.starts_with("/v1/") || c.path=="/tokenize" || c.path=="/detokenize";
            if(inference && !c.path.starts_with("/v1/mcp/") &&
               !(c.path.starts_with("/v1/models/") && c.method!="GET") &&
               (server_options.public_inference||get(get(data.get(),"subkeys"),c.credential))) return false;
            c.error("Authentication required","401 Unauthorized");return true;
        }
        if(c.path=="/admin/api/auth/api-key" && c.method=="POST"){
            c.respond("{\"api_key\":"+json_quote(master)+"}");return true;
        }
        if(c.path!="/admin/api/sub-keys") return false;
        if(master.empty()) throw invalid_argument("Configure a primary key first");
        auto next=copy_json(data.get());
        auto keys=get(next.get(),"subkeys");
        if(c.method=="GET"){
            auto list=own(json_object_new_array());
            json_object_object_foreach(keys,k,v){(void)k;json_object_array_add(list.get(),json_object_get(v));}
            c.respond("{\"sub_keys\":"+dump(list.get())+"}");return true;
        }
        auto doc=c.parse();
        auto value=str(get(doc.get(),"key"));
        validate_key(value);
        if(c.method=="POST"){
            if(value==master || get(keys,value)) throw invalid_argument("Duplicate key");
            string row="{\"key\":"+json_quote(value)+",\"name\":"+json_quote(text_field(doc.get(),"name"))+
                       ",\"created_at\":"+json_quote(iso_now())+"}";
            set_json(keys,value.c_str(),row);
            commit(std::move(next));c.respond("{\"success\":true,\"sub_key\":"+row+"}");
        }else if(c.method=="DELETE"){
            if(!get(keys,value)){c.error("Unknown key","404 Not Found");return true;}
            json_object_object_del(keys,value.c_str());
            commit(std::move(next));c.respond("{\"success\":true}");
        }else throw invalid_argument("Expected POST or DELETE");
        return true;
    }
    static void validate_name(const string& name){
        if(name.empty() || name.size()>32 || name.front()=='-' || name.front()=='_' ||
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-")!=string::npos)
            throw invalid_argument("Invalid profile name");
    }

    static string mtp_sampling(J obj,const string& fallback){
        auto option=get(obj,"mtp_sampling");
        if(!option) return fallback;
        auto mode=str(option);
        if(mode!="target" && mode!="rejection") throw invalid_argument("Invalid mtp_sampling");
        return mode;
    }
    static void validate(J settings){
        if(!json_object_is_type(settings,json_type_object)) throw invalid_argument("Expected settings object");
        for(auto name:{"enable_thinking","is_default","is_pinned","adaptive_mtp"}) flag(settings,name);
        integer(settings,"ttl_seconds",0,1,31536000);
        integer(settings,"max_tokens",128,1,8192);
        integer(settings,"max_context_window",Weights::max_context,1,Weights::max_context);
        integer(settings,"thinking_budget_tokens",-1,-1,8192);
        flag(settings,"thinking_budget_enabled");
        integer(settings,"mtp_depth",3,0,7);
        mtp_sampling(settings,"target");
        integer(settings,"top_k",0,0,248320);
        real_option(settings,"temperature",0,0,2);
        real_option(settings,"top_p",1,1e-10,1);
        real_option(settings,"min_p",0,0,1);
        real_option(settings,"repetition_penalty",1,.01,100);
        for(auto k:{"frequency_penalty","presence_penalty"}) real_option(settings,k,0,-2,2);
        auto alias=text_field(settings,"model_alias");
        if(!alias.empty() && !component(alias)) throw invalid_argument("Invalid model alias");
        if(auto obj=get(settings,"chat_template_kwargs");obj && !json_object_is_type(obj,json_type_object))
            throw invalid_argument("Expected chat_template_kwargs object");
    }
    static bool supported(const string& key){
        static const set<string> allowed={"max_tokens","temperature","top_p","top_k","min_p","repetition_penalty",
            "presence_penalty","frequency_penalty","enable_thinking","chat_template_kwargs","max_context_window",
            "thinking_budget_tokens","thinking_budget_enabled","mtp_depth","adaptive_mtp","mtp_sampling","lora_adapter","is_default","model_alias","is_pinned","ttl_seconds"};
        return allowed.contains(key);
    }
    static void merge(J dest,J src,bool profile){
        if(!json_object_is_type(src,json_type_object)) throw invalid_argument("Expected settings object");
        json_object_object_foreach(src,name,value){
            string k=name;
            if(profile && (k=="ttl_seconds" || k=="model_alias" || k=="is_default" || k=="is_pinned" || k=="lora_adapter")) continue;
            if(k=="mtp_fixed_depth" && !value) continue;
            if(!supported(k)) throw invalid_argument("Unsupported setting "+k);
            if(value) put(dest,k,value);else json_object_object_del(dest,name);
        }
        validate(dest);
    }
    static string list(J obj){
        auto rows=own(json_object_new_array());
        if(obj){
            json_object_object_foreach(obj,k,v){(void)k;json_object_array_add(rows.get(),json_object_get(v));}
        }
        return dump(rows.get());
    }
    J settings(const string& id) const {return get(get(data.get(),"models"),id);}
    string primary(const Registry& r) const {
        for(auto& [id,path]:r.paths) if(flag(settings(id),"is_default")) return id;
        return r.primary;
    }
    string resolve(const Registry& r,const string& requested,J req) const {
        auto it=r.aliases.find(requested);
        auto id=it==r.aliases.end()?requested:it->second;
        auto apply=[&](J obj){
            if(!obj) return;
            json_object_object_foreach(obj,k,v){(void)k;
                string key=k;
                if(key=="ttl_seconds" || key=="is_default" || key=="is_pinned" || key=="model_alias" || key=="lora_adapter" ||
                   key=="active_profile_name" || key=="max_context_window") continue;
                if(!get(req,key)) put(req,key,v);
            }
        };
        auto suffix=requested.find(':');
        if(suffix!=string::npos){
            auto profiles=get(get(data.get(),"profiles"),id);
            if(profiles){
                json_object_object_foreach(profiles,k,v){(void)k;
                    if(text_field(v,"api_name")==requested.substr(suffix+1)) apply(get(v,"settings"));
                }
            }
        }
        apply(settings(id));
        apply(get(get(data.get(),"global"),"sampling"));
        return id;
    }
    static map<string,string> aliases(const ModelIndex& r,J root){
        map<string,string> result;
        auto add=[&](string name,const string& id){
            if(r.paths.contains(name) || !result.emplace(name,id).second)
                throw invalid_argument("Duplicate model alias "+name);
        };
        for(auto& [id,path]:r.paths){
            auto alias=text_field(get(get(root,"models"),id),"model_alias");
            if(!alias.empty()) add(alias,id);
            auto group=get(get(root,"profiles"),id);
            if(group){
                json_object_object_foreach(group,k,v){(void)k;
                    if(flag(v,"expose_as_model")){
                        auto suffix=":"+text_field(v,"api_name");
                        add(id+suffix,id);
                        if(!alias.empty()) add(alias+suffix,id);
                    }
                }
            }
        }
        return result;
    }
    Clock::time_point expiry(const Registry& r) const {
        auto model=settings(r.active);
        if(!r.current || flag(model,"is_pinned")) return Clock::time_point::max();
        int seconds=num(model,"ttl_seconds");
        if(!seconds) seconds=num(get(data.get(),"global"),"idle_timeout_seconds");
        return seconds?r.last_used+chrono::seconds(seconds):Clock::time_point::max();
    }
    static ModelIndex scan(const Registry& registry,const Depot& depot,J root){
        ModelIndex next;
        next.paths=registry.registered;
        next.primary=registry.startup;
        auto dirs=get(get(root,"global"),"model_dirs");
        if(!server_options.dirs.empty()){
            for(auto& dir:server_options.dirs) next.discover(dir);
        }else if(dirs){
            for(size_t i=0;i<length(dirs);i++) next.discover(str(element(dirs,i)));
        }else next.discover(depot.root);
        next.discover(depot.root.parent_path()/"adapters");
        refresh(next,root);
        return next;
    }
    void discover(Registry& r,const Depot& depot) const {
        r.install(scan(r,depot,data.get()));
    }
    static void refresh(ModelIndex& index,J root){
        index.aliases=aliases(index,root);
        index.adapters.clear();
        for(auto& [id,path]:index.paths)
            index.adapters[id]=text_field(get(get(root,"models"),id),"lora_adapter");
    }
    void apply(Registry& r,const string& id,Json next,Http& c){
        auto value=get(get(next.get(),"models"),id);
        if(flag(value,"is_default")){
            auto models=get(next.get(),"models");
            json_object_object_foreach(models,k,v){
                if(id!=k) json_object_object_del(v,"is_default");
            }
        }
        auto names=aliases(r,next.get());
        auto adapter=text_field(value,"lora_adapter");
        if(!adapter.empty()){
            bool found=false;
            for(auto& [key,dir]:r.available_adapters) if(dir==adapter || key==adapter){
                adapter=dir;found=true;break;
            }
            if(!found) throw invalid_argument("Unknown registered LoRA");
            set_json(value,"lora_adapter",json_quote(adapter));
        }
        bool change=adapter!=r.adapters[id];
        string body="{\"model_id\":"+json_quote(id)+",\"settings\":"+dump(value)+"}";
        if(change && r.active==id){
            auto& engine=*r.current;
            auto old=std::move(engine.weights.adapters);
            engine.weights.adapters.clear();
            try{
                engine.weights.apply_adapter(adapter);
                commit(std::move(next));
            }catch(...){engine.weights.adapters=std::move(old);throw;}
            engine.prefix=Prefix{};
            engine.prefix.configure(r.paths.at(id),adapter,40,int(r.mode));
        }else commit(std::move(next));
        r.aliases=std::move(names);r.adapters[id]=adapter;
        c.respond(body);
    }
    bool profiles(Http& c,Registry& r,const string& id,bool global,string tail){
        auto next=copy_json(data.get());
        J group=global?get(next.get(),"templates"):object_at(get(next.get(),"profiles"),id);
        string kind=global?"template":"profile";
        bool applying=tail.ends_with("/apply");
        if(applying) tail.resize(tail.size()-6);
        if(tail.empty() && c.method=="GET"){
            c.respond("{\""+kind+"s\":"+list(group)+"}");return true;
        }
        auto old=get(group,tail);
        if(!tail.empty() && !old){c.error("Unknown "+kind,"404 Not Found");return true;}
        if(applying && c.method=="POST" && !id.empty()){
            auto config=object_at(get(next.get(),"models"),id);
            merge(config,get(old,"settings"),true);
            if(!global) set_json(config,"active_profile_name",json_quote(tail));
            else json_object_object_del(config,"active_profile_name");
            apply(r,id,std::move(next),c);return true;
        }
        if(global && !id.empty()) throw invalid_argument("Expected template application");
        auto active=global?nullptr:get(get(next.get(),"models"),id);
        bool selected=active && !tail.empty() && text_field(active,"active_profile_name")==tail;
        if(!tail.empty() && c.method=="DELETE"){
            if(selected) json_object_object_del(active,"active_profile_name");
            json_object_object_del(group,tail.c_str());
            auto names=aliases(r,next.get());
            commit(std::move(next));r.aliases=std::move(names);
            c.respond("{\"deleted\":true,\"name\":"+json_quote(tail)+"}");return true;
        }
        if((tail.empty() && c.method!="POST") || (!tail.empty() && c.method!="PUT"))
            throw invalid_argument("Invalid profile operation");
        auto doc=c.parse();J req=doc.get();
        auto name=text_field(req,old?"new_name":"name",tail);
        validate_name(name);
        if(tail!=name && get(group,name)){c.error("Duplicate "+kind,"409 Conflict");return true;}
        auto item=old?copy_json(old):own(json_object_new_object());
        set_json(item.get(),"name",json_quote(name));
        if(!old) set_json(item.get(),"created_at",json_quote(iso_now()));
        set_json(item.get(),"updated_at",json_quote(iso_now()));
        for(auto field:{"display_name","description","source_template"})
            if(get(req,field)) set_json(item.get(),field,json_quote(str(get(req,field))));
        if(text_field(item.get(),"display_name").empty()) throw invalid_argument("Missing display name");
        if(!global){
            string alias=text_field(req,"api_name",text_field(item.get(),"api_name",name));
            validate_name(alias);
            set_json(item.get(),"api_name",json_quote(alias));
            set_json(item.get(),"expose_as_model",flag(req,"expose_as_model",flag(item.get(),"expose_as_model"))?"true":"false");
        }
        if(!old || get(req,"settings")){
            auto values=own(json_object_new_object());
            if(get(req,"settings")) merge(values.get(),get(req,"settings"),true);
            put(item.get(),"settings",values.get());
        }
        if(old) json_object_object_del(group,tail.c_str());
        put(group,name,item.get());
        if(selected) set_json(active,"active_profile_name",json_quote(name));
        if(!global && flag(req,"also_save_as_template")){
            auto templates=get(next.get(),"templates");
            if(get(templates,name)){c.error("Duplicate template","409 Conflict");return true;}
            auto copy=copy_json(item.get());
            json_object_object_del(copy.get(),"api_name");json_object_object_del(copy.get(),"expose_as_model");
            put(templates,name,copy.get());
        }
        auto names=aliases(r,next.get());
        commit(std::move(next));r.aliases=std::move(names);
        c.respond("{\""+kind+"\":"+dump(item.get())+"}");return true;
    }
    bool route(Http& c,Registry& r,Depot& depot){
        if(!c.path.starts_with("/admin/api/")) return false;
        string path=c.path.substr(11);
        if(path=="server-info" && c.method=="GET"){
            c.respond("{\"host\":\"127.0.0.1\",\"port\":"+to_string(port)+",\"aliases\":[\"localhost\"]}");return true;
        }
        if(path=="profile-fields" && c.method=="GET"){
            c.respond(R"({"universal":["temperature","top_p","top_k","min_p","max_tokens","frequency_penalty","presence_penalty","repetition_penalty"],"model_specific":["enable_thinking","max_context_window","mtp_depth","adaptive_mtp","mtp_sampling","chat_template_kwargs"]})");
            return true;
        }
        if(path=="profile-templates" || path.starts_with("profile-templates/"))
            return profiles(c,r,"",true,path.size()>17?path.substr(18):"");
        if(path=="reload" && c.method=="POST"){
            discover(r,depot);
            c.respond("{\"status\":\"ok\",\"model_count\":"+to_string(r.paths.size())+"}");return true;
        }
        if((path=="models" || path=="hf/models") && c.method=="GET"){
            auto models=own(json_object_new_array());
            for(auto& [id,dir]:r.paths){
                auto cfg=own(json_object_from_file((dir+"/config.json").c_str()));
                auto type=text_field(cfg.get(),"model_type");
                auto model=own(json_tokener_parse(r.describe(id).c_str()));
                bool vlm=get(cfg.get(),"vision_config");
                uint64_t size=0;
                for(auto& file:fs::directory_iterator(dir)) if(file.is_regular_file()) size+=file.file_size();
                for(auto key:{"path","model_path"}) set_json(model.get(),key,json_quote(dir));
                set_json(model.get(),"config_model_type",json_quote(type));
                set_json(model.get(),"model_context_length",to_string(Weights::context_limit(cfg.get())));
                ifstream source(fs::path(dir)/".source");
                string repo,revision,origin;
                if(source>>repo>>revision>>origin && origin=="hf") set_json(model.get(),"repo_id",json_quote(repo));
                set_json(model.get(),"source_type",json_quote("local"));
                set_json(model.get(),"engine_type",vlm?"\"vlm\"":"\"batched\"");
                set_json(model.get(),"model_type",vlm?"\"vlm\"":"\"llm\"");
                set_json(model.get(),"name",json_quote(id));
                set_json(model.get(),"size",to_string(size));
                set_json(model.get(),"estimated_size",to_string(size));
                char label[48];
                snprintf(label,sizeof label,"%.2f GiB",size/1073741824.);
                for(auto key:{"size_formatted","estimated_size_formatted"})
                    set_json(model.get(),key,json_quote(label));
                set_json(model.get(),"pinned",flag(settings(id),"is_pinned")?"true":"false");
                set_json(model.get(),"is_default",primary(r)==id?"true":"false");
                set_json(model.get(),"settings",settings(id)?dump(settings(id)):"{}");
                json_object_array_add(models.get(),model.release());
            }
            c.respond("{\"models\":"+dump(models.get())+"}");return true;
        }
        if(!path.starts_with("models/")) return false;
        auto pos=path.find('/',7);
        if(pos==string::npos) return false;
        string id=path.substr(7,pos-7),op=path.substr(pos+1);
        if(!r.paths.contains(id)){c.error("Unknown model","404 Not Found");return true;}
        if(op=="profiles" || op.starts_with("profiles/"))
            return profiles(c,r,id,false,op.size()>8?op.substr(9):"");
        if(op.starts_with("profile-templates/")) return profiles(c,r,id,true,op.substr(18));
        if((op=="load" || op=="unload") && c.method=="POST"){
            if(op=="load") r.load(id);
            else if(r.active==id) r.unload();
            c.respond("{\"status\":\"ok\",\"model_id\":"+json_quote(id)+",\"message\":"+json_quote(op+" "+id)+"}");return true;
        }
        if(op=="lora-adapters" && c.method=="GET"){
            auto items=own(json_object_new_array());
            for(auto& [name,dir]:r.available_adapters){
                auto cfg=own(json_object_from_file((dir+"/adapter_config.json").c_str()));
                int rank=get(cfg.get(),"r")?num(cfg.get(),"r"):num(get(cfg.get(),"lora_parameters"),"rank");
                add_json(items.get(),"{\"id\":"+json_quote(name)+",\"path\":"+json_quote(dir)+",\"rank\":"+to_string(rank)+"}");
            }
            c.respond("{\"adapters\":"+dump(items.get())+"}");return true;
        }
        if(op=="generation_config" && c.method=="GET"){
            auto dir=r.paths.at(id);
            auto cfg=own(json_object_from_file((dir+"/config.json").c_str()));
            auto result=own(json_object_new_object());
            string gen=dir+"/generation_config.json";
            if(fs::is_regular_file(gen)) result=own(json_object_from_file(gen.c_str()));
            set_json(result.get(),"max_context_window",to_string(Weights::context_limit(cfg.get())));
            c.respond(dump(result.get()));return true;
        }
        if((op=="settings" && c.method=="PUT") || (op=="settings/reset" && c.method=="POST")){
            auto next=copy_json(data.get());
            auto models=get(next.get(),"models");
            if(op=="settings/reset") json_object_object_del(models,id.c_str());
            auto value=object_at(models,id);
            if(op=="settings") merge(value,c.parse().get(),false);
            json_object_object_del(value,"active_profile_name");
            apply(r,id,std::move(next),c);return true;
        }
        return false;
    }
};
