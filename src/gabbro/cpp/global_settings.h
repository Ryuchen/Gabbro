#pragma once
#include "console.h"
#include "desktop.h"
#include "host.h"

struct GlobalSettings {
    NativeState& state;
    Desktop& desktop;
    Sampling& defaults;
    bool& usage_enabled;

    struct Changes {
        optional<ModelIndex> index;
        bool key_changed;
    };
    static void read_runtime(Sampling& value,J root){
        if(auto v=get(root,"burst_decode_mode")) value.burst=str(v);
        value.burst_seconds=Sampling::burst_limit(value.burst);
        value.warm_interval=real_option(root,"gpu_keep_warm_interval",value.warm_interval,0,60);
        if(value.warm_interval && value.warm_interval<.05) throw invalid_argument("Minimum GPU tick interval is 0.05s");
        value.warm_window=integer(root,"gpu_keep_warm_idle_window",value.warm_window,0,3600);
        value.thinking_default=integer(root,"thinking_budget_tokens",value.thinking_default,-1,8192);
        value.mtp_sampling=NativeState::mtp_sampling(root,value.mtp_sampling);
        value.dflash=flag(root,"dflash_enabled",value.dflash);
        if(auto v=get(root,"mtp_strategy")) value.strategy=str(v);
        if(value.strategy!="default" && value.strategy!="cost") throw invalid_argument("Invalid mtp_strategy");
    }
    static void write_runtime(J root,const Sampling& value){
        set_json(root,"burst_decode_mode",json_quote(value.burst));
        set_json(root,"gpu_keep_warm_interval",to_string(value.warm_interval));
        set_json(root,"gpu_keep_warm_idle_window",to_string(value.warm_window));
        set_json(root,"thinking_budget_tokens",to_string(value.thinking_default));
        set_json(root,"dflash_enabled",value.dflash?"true":"false");
        set_json(root,"mtp_sampling",json_quote(value.mtp_sampling));
        set_json(root,"mtp_strategy",json_quote(value.strategy));
    }
    static string initial(){
        Sampling values;
        return "{\"chunk\":"+to_string(values.chunk)+",\"mtp_depth\":"+to_string(values.depth)+
                       ",\"adaptive_mtp\":"+(values.adaptive?"true":"false")+
                       R"(,"burst_decode_mode":"off","gpu_keep_warm_interval":0,"gpu_keep_warm_idle_window":30,"thinking_budget_tokens":-1,"dflash_enabled":false,"mtp_strategy":"cost","mtp_sampling":"target","usage":{"usage_history":true},"sampling":{"max_context_window":)"+to_string(Weights::max_context)+R"(,"max_tokens":128,"temperature":0,"top_p":1,"top_k":0,"repetition_penalty":1},)"
                       R"("server":{},"model":{},"memory":{},"scheduler":{"prefill_priority":"context"},"cache":{},"mcp":{},"huggingface":{},"network":{},"auth":{},"idle_timeout":{"idle_timeout_seconds":null},"logging":{},"ui":{"language":"zh"}})";
    }
    Changes update(J root,const Registry& models,const Depot& depot){
        auto value=defaults;
        value.chunk=integer(root,"chunk",value.chunk,32,8192);
        value.depth=integer(root,"mtp_depth",value.depth,0,7);
        value.adaptive=flag(root,"adaptive_mtp",value.adaptive);
        auto next=copy_json(state.data.get());
        auto updated=get(next.get(),"global");
        read_runtime(value,root);
        write_runtime(updated,value);
        set_json(updated,"chunk",to_string(value.chunk));
        set_json(updated,"mtp_depth",to_string(value.depth));
        set_json(updated,"adaptive_mtp",value.adaptive?"true":"false");
        auto enabled=flag(root,"usage_history",flag(get(root,"usage"),"usage_history",usage_enabled));
        set_json(updated,"usage_history",enabled?"true":"false");
        auto lang=text_field(root,"ui_language",Console::locale(state));
        if(!Console::language(lang)) throw invalid_argument("Unsupported language");
        set_json(updated,"language",json_quote(lang));
        for(auto name:{"dashboard_layout","custom_theme"}){
            J field=nullptr;
            if(!json_object_object_get_ex(root,(string("ui_")+name).c_str(),&field)) continue;
            if(field && (!json_object_is_type(field,json_type_object) || dump(field).size()>65536))
                throw invalid_argument("Expected UI preferences object");
            if(field) put(updated,name,field);
            else json_object_object_del(updated,name);
        }
        if(auto token=get(root,"hf_token")){
            auto text=str(token);
            if(text.empty()) json_object_object_del(updated,"hf_token");
            else{
                if(state.key().empty()) throw invalid_argument("Configure a primary key before saving a provider token");
                NativeState::validate_key(text);
                put(updated,"hf_token",token);
            }
        }
        J ttl=nullptr;
        if(json_object_object_get_ex(root,"idle_timeout_seconds",&ttl)){
            if(ttl){
                integer(root,"idle_timeout_seconds",0,1,31536000);
                put(updated,"idle_timeout_seconds",ttl);
            }else json_object_object_del(updated,"idle_timeout_seconds");
        }
        optional<ModelIndex> index;
        if(auto dirs=get(root,"model_dirs")){
            if(!json_object_is_type(dirs,json_type_array) || !length(dirs) || length(dirs)>32)
                throw invalid_argument("Expected one to 32 model directories");
            for(size_t i=0;i<length(dirs);i++){
                auto dir=str(element(dirs,i));
                if(!fs::path(dir).is_absolute() || dir.find('\0')!=string::npos || !fs::is_directory(dir))
                    throw invalid_argument("Expected an existing absolute model directory");
            }
            put(updated,"model_dirs",dirs);
            index=NativeState::scan(models,depot,next.get());
        }
        if(auto field=get(root,"prefill_priority")){
            string mode=str(field);
            if(mode!="context" && mode!="speed") throw invalid_argument("Unknown prefill priority");
            put(updated,"prefill_priority",field);
        }
        auto claude=object_at(updated,"claude_code");
        auto integrations=object_at(updated,"integrations");
        json_object_object_foreach(root,field,entry){
            string k=field;
            if(k.starts_with("claude_code_") || k.starts_with("integrations_") ||
               k.starts_with("web_search_") || k=="macos_say_enabled"){
                if(entry && (json_object_is_type(entry,json_type_object) || json_object_is_type(entry,json_type_array) ||
                    dump(entry).size()>4096)) throw invalid_argument("Invalid integration setting");
                bool cc=k.starts_with("claude_code_");
                auto dest=cc?claude:integrations;
                auto name=cc?k.substr(12):k.starts_with("integrations_")?k.substr(13):k;
                if(entry) put(dest,name,entry);
                else json_object_object_del(dest,name.c_str());
            }
        }
        auto sample=object_at(updated,"sampling");
        for(auto k:{"max_tokens","temperature","top_p","top_k","repetition_penalty","max_context_window"}){
            if(auto field=get(root,string("sampling_")+k)) put(sample,k,field);
        }
        NativeState::validate(sample);
        bool change_key=get(root,"api_key");
        if(change_key){
            if(!state.external_key.empty()) throw invalid_argument("Key managed by --key-file");
            auto key=str(get(root,"api_key"));
            NativeState::validate_key(key);
            if(get(get(next.get(),"subkeys"),key)) throw invalid_argument("Duplicate key");
            put(next.get(),"api_key",get(root,"api_key"));
        }
        if(get(root,"claude_code_desktop_enabled") &&
           flag(claude,"desktop_enabled")!=flag(get(get(state.data.get(),"global"),"claude_code"),"desktop_enabled")){
            if(change_key) throw invalid_argument("Change the key and Desktop integration separately");
            if(desktop.home.empty() || state.key().empty()) throw invalid_argument("Desktop integration requires a configured home and key");
            desktop.configure(flag(claude,"desktop_enabled"),state.port,state.key(),[&]{
                state.commit(std::move(next));
            });
        }else state.commit(std::move(next));
        usage_enabled=enabled;
        defaults=value;
        return {std::move(index),change_key};
    }
    string describe(const fs::path& model_directory) const {
        auto config=get(state.data.get(),"global");
        auto settings=own(json_object_new_object());
        for(auto name:{"claude_code","integrations"}) if(auto section=get(config,name)) put(settings.get(),name,section);
        auto ui=object_at(settings.get(),"ui");
        set_json(ui,"language",json_quote(Console::locale(state)));
        for(auto k:{"dashboard_layout","custom_theme"}) if(get(config,k)) put(ui,k,get(config,k));
        auto server=object_at(settings.get(),"server");
        set_json(server,"host",json_quote("127.0.0.1"));
        set_json(server,"port",to_string(state.port));
        set_json(server,"max_audio_upload_size","12");
        auto auth=object_at(settings.get(),"auth");
        set_json(auth,"api_key_set",state.key().empty()?"false":"true");
        set_json(auth,"sub_keys",NativeState::list(get(state.data.get(),"subkeys")));
        auto huggingface=object_at(settings.get(),"huggingface");
        set_json(huggingface,"token_set",get(config,"hf_token")?"true":"false");
        auto model=object_at(settings.get(),"model");
        if(auto dirs=get(config,"model_dirs")) put(model,"model_dirs",dirs);
        else set_json(model,"model_dirs","["+json_quote(model_directory.string())+"]");
        set_json(model,"single_model_mode","true");
        auto idle=object_at(settings.get(),"idle_timeout");
        put(idle,"idle_timeout_seconds",get(config,"idle_timeout_seconds"));
        auto scheduler=object_at(settings.get(),"scheduler");
        set_json(scheduler,"max_concurrent_requests","1");
        set_json(scheduler,"chunked_prefill","true");
        set_json(scheduler,"prefill_priority",json_quote(text_field(config,"prefill_priority","context")));
        auto system=object_at(settings.get(),"system");
        set_json(system,"total_memory_bytes",to_string(studio_host().memory));
        set_json(system,"ssd_total_bytes",to_string(fs::space(state.directory).capacity));
        auto sampling=object_at(settings.get(),"sampling");
        for(auto [k,v]:map<string,string>{{"max_tokens","128"},{"max_context_window",to_string(Weights::max_context)},
                {"temperature","0"},{"top_p","1"},{"top_k","0"},{"repetition_penalty","1"}}){
            auto field=get(get(config,"sampling"),k);
            set_json(sampling,k.c_str(),field?dump(field):v);
        }
        set_json(settings.get(),"success","true");
        write_runtime(settings.get(),defaults);
        set_json(settings.get(),"chunk",to_string(defaults.chunk));
        set_json(settings.get(),"mtp_depth",to_string(defaults.depth));
        set_json(settings.get(),"adaptive_mtp",defaults.adaptive?"true":"false");
        set_json(object_at(settings.get(),"usage"),"usage_history",usage_enabled?"true":"false");
        return dump(settings.get());
    }
};
