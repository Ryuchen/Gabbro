#pragma once
#include "settings.h"

struct Console {
    fs::path directory;
    static bool language(const string& lang){
        static const set<string> known={"cs","de","en","es","fr","it","ja","ko","pt-BR","ru","zh-TW","zh"};
        return known.contains(lang);
    }
    static string locale(const NativeState& state){
        return text_field(get(state.data.get(),"global"),"language","zh");
    }
    void stats(Http& c,NativeState& state,History& history,Registry& models,Activity& activity){
        auto row=history.totals(c.params["model"],c.params["scope"]=="alltime");
        auto stats=own(json_object_new_object());
        auto result=stats.get();
        int i=0;
        for(auto k:{"total_requests","total_prompt_tokens","total_completion_tokens","total_cached_tokens"})
            set_json(result,k,to_string(int64_t(row[i++])));
        set_json(result,"cache_efficiency",to_string(row[1]?100*row[3]/row[1]:0));
        set_json(result,"avg_prefill_tps",to_string(row[4]?(row[1]-row[3])/row[4]:0));
        set_json(result,"avg_generation_tps",to_string(row[5]?max(0.,row[2]-row[0])/row[5]:0));
        set_json(result,"port",to_string(state.port));
        set_json(result,"api_key_set",state.key().empty()?"false":"true");
        set_json(result,"engines",string("{\"native\":{\"name\":\"oMLX Native\",\"version\":")+json_quote(native_version)+
            "},\"mlx\":{\"name\":\"MLX\",\"version\":\"0.32.5\"}}");
        auto summary=own(json_tokener_parse(activity.summary().c_str()));
        auto list=get(summary.get(),"models");
        auto bytes=mx::get_active_memory();
        uint64_t memory=0;
        size_t size=sizeof memory;
        sysctlbyname("hw.memsize",&memory,&size,nullptr,0);
        set_json(summary.get(),"model_memory_used",to_string(bytes));
        set_json(summary.get(),"model_memory_max",to_string(memory));
        if(models.current){
            if(!length(list)) add_json(list,"{\"id\":"+json_quote(models.active)+",\"active_requests\":0}");
            auto model=element(list,0);
            char label[48];
            snprintf(label,sizeof label,"%.2f GiB",bytes/1073741824.);
            set_json(model,"actual_size_formatted",json_quote(label));
            set_json(model,"actual_size",to_string(bytes));
            set_json(model,"pinned",flag(state.settings(models.active),"is_pinned")?"true":"false");
            set_json(model,"request_abort","true");
            if(activity.current){
                auto& a=*activity.current;
                auto dt=seconds(a.started);
                if(a.generated) set_json(model,"generating","[{\"request_id\":"+json_quote(a.id)+
                    ",\"generated_tokens\":"+to_string(a.generated)+",\"tokens_per_second\":"+to_string(dt>0?a.generated/dt:0)+"}]");
            }
        }
        put(result,"active_models",summary.get());
        c.respond(dump(result));
    }
    bool route(Http& c,const NativeState& state) const {
        if(c.method!="GET") return false;
        string rel,mime;
        bool asset=c.path.starts_with("/admin/static/");
        if(asset){
            rel=c.path.substr(7);
            static const map<string,string> types={
                {".svg","image/svg+xml"},{".png","image/png"},{".woff2","font/woff2"},
                {".ttf","font/ttf"},{".json","application/json"},{".css","text/css"},
                {".js","text/javascript"},{".webp","image/webp"},{".woff","font/woff"}
            };
            auto type=types.find(fs::path(rel).extension().string());
            if(type==types.end() || rel.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/_.-")!=string::npos ||
               rel.find("..")!=string::npos){
                c.error("Unknown asset","404 Not Found");return true;
            }
            mime=type->second;
        }else{
            bool root=c.path=="/" || c.path=="/admin" || c.path=="/admin/";
            if(!root && c.path!="/admin/dashboard" && c.path!="/admin/chat") return false;
            bool admin=state.is_admin(c);
            if((root && admin) || (!root && !admin)){
                c.started=true;
                c.send_all(string("HTTP/1.1 302 Found\r\nLocation: ")+(admin?"/admin/dashboard":"/admin")+
                    "\r\nCache-Control: no-store\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                return true;
            }
            auto lang=locale(state);
            if(!language(lang)) throw runtime_error("Invalid UI language");
            rel=(root?"login":c.path.substr(7))+"."+lang+".html";
            mime="text/html; charset=utf-8";
        }
        auto file=directory/rel;
        error_code ec;
        auto real=fs::canonical(file,ec);
        if(ec || real!=file || !fs::is_regular_file(real)){
            c.error("Missing UI asset","404 Not Found");return true;
        }
        ifstream input(file,ios::binary);
        string data(fs::file_size(file),'\0');
        if(!input.read(data.data(),data.size())) throw runtime_error("Cannot read UI asset");
        if(!asset){
            auto theme=get(get(state.data.get(),"global"),"custom_theme");
            if(theme){
                auto pos=data.find("window._customTheme = null;");
                if(pos!=string::npos){
                    auto value=dump(theme);
                    for(size_t i=0;(i=value.find('<',i))!=string::npos;i+=6) value.replace(i,1,"\\u003c");
                    data.replace(pos+22,4,value);
                }
            }
        }
        c.started=true;
        c.send_all("HTTP/1.1 200 OK\r\nContent-Type: "+mime+
            "\r\nCache-Control: "+(asset?"private, max-age=300":"no-store")+
            "\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\n"
            "Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval'; img-src 'self' blob: data:; "
            "font-src 'self' data:; media-src 'self' blob: data:; worker-src 'self' blob:; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'none'\r\nConnection: close\r\nContent-Length: "+
            to_string(data.size())+"\r\n\r\n");
        c.send_all(data);
        return true;
    }
};
