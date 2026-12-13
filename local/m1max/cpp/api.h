#pragma once
#include "http.h"
#include "decode.h"
#include "tokenizer.h"
#include <libproc.h>
#include <sys/resource.h>

const string model_id="Qwen4-35B-A3B-oQ3e-mtp";

inline int integer(J obj,const string& name,int fallback,int lo,int hi){
    auto item=get(obj,name);
    if(!item) return fallback;
    auto n=json_object_get_int64(item);
    if(!json_object_is_type(item,json_type_int) || n<lo || n>hi)
        throw invalid_argument("Invalid "+name);
    return int(n);
}
inline double real_option(J obj,const string& name,double fallback,double lo,double hi){
    auto item=get(obj,name);
    if(!item) return fallback;
    auto n=json_object_get_double(item);
    if((!json_object_is_type(item,json_type_double) && !json_object_is_type(item,json_type_int)) ||
       !isfinite(n) || n<lo || n>hi) throw invalid_argument("Invalid "+name);
    return n;
}
inline bool flag(J obj,const string& name,bool fallback=false){
    auto item=get(obj,name);
    if(!item) return fallback;
    if(!json_object_is_type(item,json_type_boolean)) throw invalid_argument("Invalid "+name);
    return json_object_get_boolean(item);
}

// Buffer partial UTF-8 characters and any suffix that could begin a stop string.
struct Text {
    vector<string> stops;
    string pending,output;
    function<void(const string&)> emit;
    bool flush(bool final=false){
        size_t end=pending.size();
        bool hit=false;
        for(auto& stop:stops){
            auto pos=pending.find(stop);
            if(pos!=string::npos){end=min(end,pos);hit=true;}
        }
        if(!hit && !final){
            for(auto& stop:stops){
                for(size_t n=1;n<stop.size() && n<=pending.size();n++)
                    if(pending.compare(pending.size()-n,n,stop,0,n)==0) end=min(end,pending.size()-n);
            }
        }
        string piece;
        size_t i=0;
        while(i<end){
            unsigned char c=pending[i];
            size_t count=c<128?1:c>=194 && c<=223?2:c>=224 && c<=239?3:c>=240 && c<=244?4:0;
            if(i+count>end && !final && !hit) break;
            bool valid=count && i+count<=end;
            for(size_t j=1;valid && j<count;j++)
                valid=((unsigned char)pending[i+j]&192)==128;
            if(valid && count>2){
                unsigned char d=pending[i+1];
                valid=!(c==224 && d<160) && !(c==237 && d>=160) &&
                      !(c==240 && d<144) && !(c==244 && d>=144);
            }
            if(valid){piece.append(pending,i,count);i+=count;}
            else{piece+="\xef\xbf\xbd";i++;}
        }
        if(hit) pending.clear(); else pending.erase(0,i);
        if(!piece.empty()){output+=piece;emit(piece);}
        return !hit;
    }
};
struct Resources {
    rusage_info_v6 r{};
    int64_t cpu_ns=0;
    bool available=false;
    Resources(){
        available=proc_pid_rusage(getpid(),RUSAGE_INFO_V6,(rusage_info_t*)&r)==0;
        struct rusage usage{};
        getrusage(RUSAGE_SELF,&usage);
        for(auto t:{usage.ru_utime,usage.ru_stime}) cpu_ns+=t.tv_sec*1000000000LL+t.tv_usec*1000;
    }

};

struct Service {
    Tokenizer tokenizer;
    Weights weights;
    Sampling defaults;
    int64_t serial=0;
    Service(const string& path,Sampling opts):tokenizer(path),weights(path),defaults(opts){}
    void serve(Http& client){
        client.read_request();
        if(client.method=="GET" && client.path=="/health"){
            client.respond(R"({"status":"ok","runtime":"C++/MLX","ready":true})");
            return;
        }
        if(client.method=="GET" && client.path=="/v1/models"){
            client.respond(R"({"object":"list","data":[{"object":"model","created":0,"owned_by":"local","id":)"+json_quote(model_id)+"}]}");
            return;
        }
        bool chat=client.path=="/v1/chat/completions";
        if(client.method!="POST" || (!chat && client.path!="/v1/completions")){
            client.error("Unsupported endpoint","404 Not Found");return;
        }
        unique_ptr<json_tokener,decltype(&json_tokener_free)> parser(json_tokener_new(),json_tokener_free);
        json_tokener_set_flags(parser.get(),JSON_TOKENER_STRICT|JSON_TOKENER_VALIDATE_UTF8);
        auto root=own(json_tokener_parse_ex(parser.get(),client.body.data(),int(client.body.size())));
        J req=root.get();
        if(!json_object_is_type(req,json_type_object)) throw invalid_argument("Expected JSON object");
        if(get(req,"model") && str(get(req,"model"))!=model_id){
            client.error("Model not loaded","404 Not Found");return;
        }
        for(auto field:{"tools","tool_choice","functions","logit_bias","response_format","logprobs","suffix","best_of"})
            if(get(req,field)) throw invalid_argument(string("Unsupported option ")+field);
        for(auto field:{"frequency_penalty","presence_penalty"})
            real_option(req,field,0,0,0);
        integer(req,"n",1,1,1);
        Sampling opts=defaults;
        opts.limit=integer(req,"max_completion_tokens",integer(req,"max_tokens",128,1,8192),1,8192);
        opts.temperature=real_option(req,"temperature",0,0,2);
        opts.top_p=real_option(req,"top_p",1,1e-10,1);
        opts.top_k=integer(req,"top_k",0,0,248320);
        if(get(req,"seed")) opts.rng.seed(integer(req,"seed",0,0,INT_MAX));
        else opts.rng.seed(random_device{}());
        bool stream=flag(req,"stream");
        bool include_usage=flag(get(req,"stream_options"),"include_usage");
        vector<int> ids;
        if(chat){
            auto kwargs=get(req,"chat_template_kwargs");
            bool thinking=flag(kwargs,"enable_thinking",flag(req,"enable_thinking"));
            ids=tokenizer.chat(get(req,"messages"),thinking);
        }else{
            J prompt=get(req,"prompt");
            if(json_object_is_type(prompt,json_type_array)){
                for(size_t i=0;i<json_object_array_length(prompt);i++){
                    J id=json_object_array_get_idx(prompt,i);
                    if(!json_object_is_type(id,json_type_int) || json_object_get_int64(id)<0 ||
                       json_object_get_int64(id)>=248320) throw invalid_argument("Invalid token ID");
                    ids.push_back(json_object_get_int(id));
                }
            }else tokenizer.encode(str(prompt),ids);
        }
        if(ids.empty() || ids.size()+opts.limit>16384) throw invalid_argument("Expected 1 to 16384 total tokens");
        bool return_ids=flag(req,"return_token_ids");
        if(return_ids && stream) throw invalid_argument("return_token_ids requires non-streaming output");
        string token_list;
        Text text;

        J stop=get(req,"stop");
        if(json_object_is_type(stop,json_type_array)){
            if(json_object_array_length(stop)>4) throw invalid_argument("Maximum four stop strings");
            for(size_t i=0;i<json_object_array_length(stop);i++) text.stops.push_back(str(json_object_array_get_idx(stop,i)));
        }else if(stop) text.stops.push_back(str(stop));
        for(auto& s:text.stops) if(s.empty() || s.size()>256) throw invalid_argument("Invalid stop string");
        string id=(chat?"chatcmpl-":"cmpl-")+to_string(getpid())+"-"+to_string(++serial);
        string kind=chat?(stream?"chat.completion.chunk":"chat.completion"):"text_completion";
        string head="{\"id\":"+json_quote(id)+",\"object\":"+json_quote(kind)+",\"created\":"+
            to_string(time(nullptr))+",\"model\":"+json_quote(model_id)+",\"choices\":[";
        auto choice=[&](string content,string finish){
            string item=chat?(stream?"\"delta\":" : "\"message\":")+content:"\"text\":"+content;
            return head+"{\"index\":0,"+item+",\"finish_reason\":"+finish+"}]";
        };
        if(stream){
            client.stream();
            if(chat) client.event(choice(R"({"role":"assistant","content":""})","null")+"}");
        }
        text.emit=[&](const string& piece){
            if(stream) client.event(choice(chat?"{\"content\":"+json_quote(piece)+"}":json_quote(piece),"null")+"}");
        };
        mx::reset_peak_memory();
        Resources before;
        auto stats=generate(weights,ids,opts,[&](int token){
            if(return_ids) token_list+=(token_list.empty()?"":",")+to_string(token);
            text.pending+=tokenizer.tokens.at(token);

            return text.flush();
        });
        text.flush(true);
        Resources after;
        string finish=stats.stopped?"\"stop\"":"\"length\"";
        string usage="\"usage\":{\"prompt_tokens\":"+to_string(ids.size())+",\"completion_tokens\":"+
            to_string(stats.generated)+",\"total_tokens\":"+to_string(ids.size()+stats.generated)+"}";
        double rate=stats.generated>1?(stats.generated-1)/(stats.total-stats.ttft):0;
        string metrics="\"metrics\":{\"ttft_s\":"+to_string(stats.ttft)+",\"elapsed_s\":"+to_string(stats.total)+
            ",\"decode_tps\":"+to_string(rate)+",\"drafted\":"+to_string(stats.drafted)+
            ",\"accepted\":"+to_string(stats.accepted)+",\"mlx_peak_bytes\":"+to_string(mx::get_peak_memory())+
            ",\"footprint_end_bytes\":"+to_string(after.r.ri_phys_footprint)+
            ",\"cpu_ns\":"+to_string(after.cpu_ns-before.cpu_ns)+
            ",\"process_energy_nj\":"+(before.available && after.available && after.r.ri_energy_nj>=before.r.ri_energy_nj?to_string(after.r.ri_energy_nj-before.r.ri_energy_nj):"null")+"}";
        cerr<<"{"<<usage<<","<<metrics<<"}\n";
        if(stream){
            client.event(choice(chat?"{}":"\"\"",finish)+"}");
            if(include_usage) client.event(head+"],"+usage+","+metrics+"}");
            client.event("[DONE]");
        }else{
            auto content=chat?"{\"role\":\"assistant\",\"content\":"+json_quote(text.output)+"}":json_quote(text.output);
            string optional_ids=return_ids?",\"token_ids\":["+token_list+"]":"";
            client.respond(choice(content,finish)+","+usage+","+metrics+optional_ids+"}");

        }
    }
};
