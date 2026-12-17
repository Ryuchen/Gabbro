#pragma once
#include "settings.h"

struct Desktop {
    fs::path home;
    static constexpr auto id="00000000-0000-4000-8000-0000000000aa";
    static Json read(const fs::path& path,string* original=nullptr){
        if(fs::is_symlink(path)) throw invalid_argument("Unexpected Desktop configuration symlink");
        if(!fs::exists(path)) return own(json_object_new_object());
        if(!fs::is_regular_file(path)) throw invalid_argument("Invalid Desktop configuration");
        auto size=fs::file_size(path);
        if(size>4*1024*1024) throw invalid_argument("Invalid Desktop configuration");
        ifstream input(path,ios::binary);
        string bytes(size,0);
        if(!input.read(bytes.data(),bytes.size())) throw runtime_error("Cannot read Desktop configuration");
        auto data=own(json_tokener_parse(bytes.c_str()));
        if(original) *original=std::move(bytes);
        if(!json_object_is_type(data.get(),json_type_object)) throw invalid_argument("Expected Desktop configuration object");
        return data;
    }
    bool configure(bool apply,int port,const string& key,const function<void()>& commit={}){
        auto dir=home/"Library/Application Support",library=dir/"Claude-3p/configLibrary";
        vector<fs::path> paths={dir/"Claude/claude_desktop_config.json",dir/"Claude-3p/claude_desktop_config.json",
            library/"_meta.json",library/(string(id)+".json")};
        vector<Json> docs;
        vector<string> original;
        for(auto& path:paths){
            for(auto parent=path.parent_path();parent!=home;parent=parent.parent_path())
                if(parent.empty() || parent==parent.root_path() || fs::is_symlink(parent)) throw invalid_argument("Invalid Desktop directory");
            docs.push_back(read(path,&original.emplace_back()));
        }
        auto meta=docs[2].get(),profile=docs[3].get();
        auto prior=text_field(meta,"appliedId");
        if(!apply && prior!=id && !get(profile,"_nativePriorMode")){
            if(commit) commit();
            return false;
        }
        auto list=own(json_object_new_array());
        if(auto entries=get(meta,"entries")){
            if(!json_object_is_type(entries,json_type_array)) throw invalid_argument("Invalid Desktop profiles");
            for(size_t i=0;i<length(entries);i++){
                auto item=element(entries,i);
                if(text_field(item,"id")!=id) json_object_array_add(list.get(),json_object_get(item));
            }
        }
        if(apply){
            if(!get(profile,"_nativePriorMode"))
                set_json(profile,"_nativePriorMode",json_quote(text_field(docs[0].get(),"deploymentMode","1p")));
            if(!prior.empty() && prior!=id) set_json(profile,"_nativePriorId",json_quote(prior));
            add_json(list.get(),"{\"id\":"+json_quote(id)+",\"name\":\"Gabbro\"}");
            set_json(meta,"appliedId",json_quote(id));
            set_json(profile,"inferenceProvider","\"gateway\"");
            set_json(profile,"inferenceGatewayBaseUrl",json_quote("http://127.0.0.1:"+to_string(port)));
            set_json(profile,"inferenceGatewayApiKey",json_quote(key.empty()?"gabbro":key));
            set_json(profile,"inferenceGatewayAuthScheme","\"bearer\"");
            set_json(profile,"disableDeploymentModeChooser","true");
            set_json(profile,"chatTabEnabled","true");
        }else if(prior==id){
            if(auto old=get(profile,"_nativePriorId")) put(meta,"appliedId",old);
            else json_object_object_del(meta,"appliedId");
        }
        put(meta,"entries",list.get());
        for(int i:{0,1}) set_json(docs[i].get(),"deploymentMode",json_quote(apply?"3p":text_field(profile,"_nativePriorMode","1p")));
        if(!apply){
            for(auto k:{"inferenceProvider","inferenceGatewayBaseUrl","inferenceGatewayApiKey","inferenceGatewayAuthScheme",
                        "_nativePriorId","_nativePriorMode","chatTabEnabled"}) json_object_object_del(profile,k);
            set_json(profile,"disableDeploymentModeChooser","false");
        }
        size_t written=0;
        try{
            for(;written<paths.size();written++){
                auto& path=paths[written];
                auto backup=path.string()+".bak";
                if(!original[written].empty() && !fs::exists(backup)) publish_config(backup,original[written]);
                publish_config(path,dump(docs[written].get()));
            }
            if(commit) commit();
        }catch(...){
            bool failed=false;
            while(written){
                --written;
                try{
                    if(original[written].empty()) fs::remove(paths[written]);
                    else publish_config(paths[written],original[written]);
                }catch(const exception& e){
                    failed=true;
                    cerr<<"Desktop rollback failed for "<<paths[written]<<": "<<e.what()<<endl;
                }
            }
            if(failed) throw runtime_error("Desktop configuration rollback incomplete");
            throw;
        }
        return true;
    }
    bool route(Http& c,NativeState& state){
        const string prefix="/admin/api/claude-desktop/";
        if(!c.path.starts_with(prefix)) return false;
        auto action=c.path.substr(prefix.size());
        bool applied=false;
        if(c.method=="POST" && (action=="configure" || action=="restore")){
            if(home.empty()){c.error("No Desktop home configured","503 Service Unavailable");return true;}
            if(state.key().empty()){c.error("Configure a primary key first","403 Forbidden");return true;}
            auto req=c.body.empty()?own(json_object_new_object()):c.parse();
            if(flag(req.get(),"restart_desktop")) throw invalid_argument("Restart Claude Desktop manually");
            auto port=integer(req.get(),"port",state.port,1024,65535);
            auto key=text_field(req.get(),"api_key");
            if(port!=state.port && key.empty()) throw invalid_argument("Explicit gateway key required for a different port");
            if(!key.empty()) NativeState::validate_key(key);
            applied=configure(action=="configure",port,key.empty()?state.key():key);
        }else if(c.method!="GET" || action!="status") return false;
        bool configured=false;
        if(!home.empty()){
            auto library=home/"Library/Application Support/Claude-3p/configLibrary";
            auto meta=read(library/"_meta.json"),profile=read(library/(string(id)+".json"));
            configured=text_field(meta.get(),"appliedId")==id && text_field(profile.get(),"inferenceProvider")=="gateway" &&
                text_field(profile.get(),"inferenceGatewayBaseUrl").starts_with("http://127.0.0.1:");
        }
        c.respond(string("{\"success\":true,\"profile_id\":")+json_quote(id)+",\"configured\":"+(configured?"true":"false")+
            ",\"applied\":"+(applied?"true":"false")+"}");
        return true;
    }
};
