#pragma once
#include "device.h"
#include "settings.h"
#include <zlib.h>

struct Recipes {
    static Json decode(string value){
        auto start=value.find_first_not_of(" \n\r\t");
        if(start==string::npos) throw invalid_argument("Empty recipe");
        value=value.substr(start,value.find_last_not_of(" \n\r\t")-start+1);
        string_view prefix=value.starts_with("omlx-recipe:1:")?"omlx-recipe:1:":"gabbro-recipe:1:";
        if(!value.starts_with(prefix)) throw invalid_argument("Expected gabbro-recipe:1:");
        value.erase(0,prefix.size());
        if(value.empty() || value.size()>8192 || value.size()%4==1 ||
           value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=string::npos)
            throw invalid_argument("Invalid recipe encoding");
        replace(value.begin(),value.end(),'-','+');
        replace(value.begin(),value.end(),'_','/');
        auto compressed=Tokenizer::unbase64(value);
        unsigned char bytes[16385]{};
        uLongf length=sizeof(bytes)-1;
        uLong packed=compressed.size();
        if(uncompress2(bytes,&length,reinterpret_cast<const Bytef*>(compressed.data()),&packed)!=Z_OK ||
           packed!=compressed.size() || memchr(bytes,0,length)) throw invalid_argument("Invalid compressed recipe");
        unique_ptr<json_tokener,decltype(&json_tokener_free)> parser(json_tokener_new(),json_tokener_free);
        json_tokener_set_flags(parser.get(),JSON_TOKENER_STRICT|JSON_TOKENER_VALIDATE_UTF8);
        auto doc=own(json_tokener_parse_ex(parser.get(),reinterpret_cast<char*>(bytes),int(length+1)));
        if(!json_object_is_type(doc.get(),json_type_object) || json_object_object_length(doc.get())>120)
            throw invalid_argument("Invalid recipe object");
        return doc;
    }
    static Json summary(J row){
        auto out=own(json_object_new_object());
        auto key=text_field(row,"id");
        if(key.empty() || key.size()>16 || key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789")!=string::npos)
            throw invalid_argument("Invalid benchmark ID");
        set_json(out.get(),"benchmark_id",json_quote(key));
        set_json(out.get(),"benchmark_url",json_quote("https://omlx.ai/benchmarks/performance/"+key));
        for(auto name:{"pp_tps","tg_tps","quantization","omlx_version","created_at","context_profile","memory_gb"})
            if(auto v=get(row,name)) put(out.get(),name,v);
        return out;
    }
    static string candidates(const string& id){
        auto device=own(json_tokener_parse(device_info_json().c_str()));
        string query="?chip="+encode_url(text_field(device.get(),"chip_name"))+
            "&variant="+encode_url(text_field(device.get(),"chip_variant"))+"&memory_gb="+to_string(num(device.get(),"memory_gb"))+
            "&model="+encode_url(id)+"&context=4096";
        auto result=own(json_object_new_object());
        bool found=false;
        for(string key:{"pp","tg"}){
            auto data=Transfer::meta("https://omlx.ai/api/benchmarks/best"+query+"&limit=3&sort="+key);
            auto rows=get(data.get(),"results");
            if(!json_object_is_type(rows,json_type_array)) throw runtime_error("Unexpected benchmark response");
            auto group=own(json_object_new_array());
            for(size_t i=0;i<length(rows);i++){
                auto row=element(rows,i);
                if(!get(row,"id")) continue;
                json_object_array_add(group.get(),summary(row).release());
                found=true;
            }
            put(result.get(),"by_"+key,group.get());
        }
        set_json(result.get(),"found",found?"true":"false");
        set_json(result.get(),"model_name",json_quote(id));
        set_json(result.get(),"context_length","4096");
        put(result.get(),"device",device.get());
        set_json(result.get(),"search_url",json_quote("https://omlx.ai/benchmarks/performance"+query));
        return dump(result.get());
    }
    static bool route(Http& c,NativeState& state,Registry& models,Maintenance& maintenance,shared_ptr<Http> incoming){
        string prefix="/admin/api/models/";
        if(!c.path.starts_with(prefix)) return false;
        size_t pos=c.path.find("/settings/",prefix.size());
        if(pos==string::npos) return false;
        string id=c.path.substr(prefix.size(),pos-prefix.size()),op=c.path.substr(pos+10);
        if(op!="recipe" && op!="optimal") return false;
        if(!models.paths.contains(id)){c.error("Unknown model","404 Not Found");return true;}
        if(c.method=="GET" && op=="optimal"){
            maintenance.submit(std::move(incoming),[id]{return candidates(id);});
            return true;
        }
        if(c.method!="POST") throw invalid_argument("Expected POST");
        auto req=c.parse(),result=own(json_object_new_object()),snapshot=own(json_object_new_object());
        if(op=="recipe") snapshot=decode(text_field(req.get(),"recipe"));
        else{
            auto key=text_field(req.get(),"benchmark_id");
            if(key.empty() || key.size()>16 || key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789")!=string::npos)
                throw invalid_argument("Invalid benchmark ID");
            try{
                auto row=Transfer::meta("https://omlx.ai/api/benchmarks/"+key);
                auto settings=get(row.get(),"model_settings");
                if(!json_object_is_type(settings,json_type_object) || !json_object_object_length(settings))
                    throw invalid_argument("No settings snapshot");
                if(text_field(row.get(),"id")!=key) throw invalid_argument("Mismatched benchmark ID");
                result=summary(row.get());snapshot=copy_json(settings);
            }catch(const runtime_error& e){c.error(e.what(),"502 Bad Gateway");return true;}
        }
        auto next=copy_json(state.data.get());
        auto dest=object_at(get(next.get(),"models"),id);
        auto before=dump(dest);
        auto filtered=own(json_object_new_object()),skipped=own(json_object_new_array());
        for(auto field:{"temperature","top_p","top_k","min_p","repetition_penalty","presence_penalty","frequency_penalty",
                        "max_tokens","max_context_window","enable_thinking","mtp_depth","adaptive_mtp","mtp_sampling"})
            json_object_object_del(dest,field);
        json_object_object_foreach(snapshot.get(),key,v){
            string k=key;
            if(json_object_is_type(v,json_type_string) && str(v).size()>500) throw invalid_argument("Recipe string too long");
            if(!v || k=="benchmark_context") continue;
            if(!NativeState::supported(k) || k=="ttl_seconds" || k=="is_default" || k=="is_pinned" || k=="model_alias" || k=="lora_adapter"){
                add_json(skipped.get(),"{\"feature\":"+json_quote(k)+",\"reason\":\"Unavailable for native profiles\"}");
                continue;
            }
            if(k=="max_context_window" && json_object_get_int64(v)>models.context_limit(id)){
                add_json(skipped.get(),R"({"feature":"max_context_window","reason":"Exceeds the native model limit"})");
                continue;
            }
            put(filtered.get(),k,v);
        }
        NativeState::merge(dest,filtered.get(),true);
        json_object_object_del(dest,"active_profile_name");
        set_json(result.get(),"changed",before==dump(dest)?"false":"true");
        set_json(result.get(),"success","true");
        set_json(result.get(),"requires_reload","false");
        set_json(result.get(),"model_id",json_quote(id));
        put(result.get(),"applied",filtered.get());
        put(result.get(),"skipped",skipped.get());
        put(result.get(),"settings",dest);
        state.commit(std::move(next));
        c.respond(dump(result.get()));
        return true;
    }
};
