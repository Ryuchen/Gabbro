#pragma once
#include "http.h"
#include "decode.h"
#include "tokenizer.h"
#include <libproc.h>
#include <sys/resource.h>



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

#include "console.h"
#include "features.h"
#include "protocols.h"

struct Service {
    StoredResponses store;
    Registry models;
    Sampling defaults;
    int64_t serial=0;
    Service(const string& path,Sampling opts,const map<string,string>& extra):models(path,extra),defaults(opts){}
    void serve(Http& client){
        client.read_request();
        if(client.method=="GET" && (client.path=="/" || client.path=="/admin" || client.path=="/admin/")){
            console_page(client);
            return;
        }
        if(models.route(client) || store.route(client)) return;
        Protocol wire(client,store);
        bool decision=client.path=="/v1/decisions" || client.path=="/v1/systemone";
        bool chat=wire.alternate() || client.path=="/v1/chat/completions";
        bool tokenize=client.path=="/v1/tokenize" || client.path=="/tokenize";
        bool detokenize=client.path=="/v1/detokenize" || client.path=="/detokenize";
        if(client.method!="POST" || (!decision && !chat && !tokenize && !detokenize && client.path!="/v1/completions" &&
           client.path!="/v1/embeddings" && client.path!="/v1/rerank")){
            client.error("Unsupported endpoint","404 Not Found");return;
        }
        unique_ptr<json_tokener,decltype(&json_tokener_free)> parser(json_tokener_new(),json_tokener_free);
        json_tokener_set_flags(parser.get(),JSON_TOKENER_STRICT|JSON_TOKENER_VALIDATE_UTF8);
        auto root=own(json_tokener_parse_ex(parser.get(),client.body.data(),int(client.body.size())));
        J req=root.get();
        if(!json_object_is_type(req,json_type_object)) throw invalid_argument("Expected JSON object");
        string model_id=get(req,"model")?str(get(req,"model")):models.primary;
        if(!models.paths.contains(model_id)){client.error("Unknown model","404 Not Found");return;}
        if(wire.alternate()) wire.prepare(req,model_id);
        auto& engine=models.load(model_id);
        auto& tokenizer=engine.tokenizer;
        auto& weights=engine.weights;
        if(decision){Readout{engine}.decisions(client,req,model_id,client.path=="/v1/systemone");return;}
        if(client.path=="/v1/embeddings"){Readout{engine}.embeddings(client,req,model_id);return;}
        if(client.path=="/v1/rerank"){Readout{engine}.rerank(client,req,model_id);return;}
        J tools=get(req,"tools");
        if(tools && length(tools)==0) tools=nullptr;
        string forced,tool_prefix;
        bool required=false;
        if(auto mode=get(req,"tool_choice")){
            if(json_object_is_type(mode,json_type_string)){
                auto name=str(mode);
                if(name=="none") tools=nullptr;
                else if(name=="required" || name=="any") required=true;
                else if(name!="auto") throw invalid_argument("Unsupported tool_choice");
            }else{
                forced=str(get(get(mode,"function")?get(mode,"function"):mode,"name"));
                if(!tools || !function_for(tools,forced)) throw invalid_argument("Tool not declared");
                required=true;
            }
        }
        if(required && (!tools || !chat)) throw invalid_argument("Expected chat tools");
        if(detokenize){
            auto ids=input_tokens(tokenizer,get(req,"tokens"));
            Text decoded;
            decoded.emit=[](const string&){};
            for(auto id:ids) decoded.pending+=tokenizer.tokens.at(id);
            decoded.flush(true);
            client.respond("{\"prompt\":"+json_quote(decoded.output)+"}");
            return;
        }
        for(auto field:{"functions","response_format","suffix","best_of"})
            if(get(req,field)) throw invalid_argument(string("Unsupported option ")+field);
        if(flag(req,"logprobs")) throw invalid_argument("Unsupported option logprobs");
        integer(req,"n",1,1,1);
        Sampling opts=defaults;
        opts.limit=integer(req,"max_completion_tokens",integer(req,"max_tokens",128,1,8192),1,8192);
        opts.temperature=real_option(req,"temperature",0,0,2);
        opts.top_p=real_option(req,"top_p",1,1e-10,1);
        opts.min_p=real_option(req,"min_p",0,0,1);
        opts.frequency=real_option(req,"frequency_penalty",0,-2,2);
        opts.presence=real_option(req,"presence_penalty",0,-2,2);
        opts.repetition=real_option(req,"repetition_penalty",1,0.01,100);
        if(auto bias=get(req,"logit_bias")){
            if(!json_object_is_type(bias,json_type_object)) throw invalid_argument("Expected logit_bias object");
            json_object_object_foreach(bias,key,value){
                int token;
                auto end=key+strlen(key);
                auto parsed=from_chars(key,end,token);
                if(parsed.ec!=errc{} || parsed.ptr!=end || token<0 || token>=248320 || !value)
                    throw invalid_argument("Invalid logit_bias token");
                opts.bias.emplace(token,real_option(bias,key,0,-100,100));
            }
        }
        opts.top_k=integer(req,"top_k",0,0,248320);
        if(get(req,"seed")) opts.rng.seed(integer(req,"seed",0,0,INT_MAX));
        else opts.rng.seed(random_device{}());
        bool stream=flag(req,"stream");
        bool include_usage=flag(get(req,"stream_options"),"include_usage");
        Vision media(weights);
        vector<int> ids;
        if(chat || (tokenize && get(req,"messages"))){
            auto kwargs=get(req,"chat_template_kwargs");
            bool thinking=flag(kwargs,"enable_thinking",flag(req,"enable_thinking"));
            ids=tokenizer.chat(get(req,"messages"),thinking,&media,tools,flag(req,"add_generation_prompt",true));
            if(required){
                if(thinking) throw invalid_argument("Forced tools require thinking off");
                ids.push_back(248058);
                tokenizer.encode("\n",ids);
                tool_prefix="<tool_call>\n";
                if(!forced.empty()){
                    auto opener="<function="+forced+">\n";
                    tokenizer.encode(opener,ids);
                    tool_prefix+=opener;
                }
            }
            if(!media.spans.empty()) media.prepare(int(ids.size()));

        }else{
            ids=input_tokens(tokenizer,get(req,"prompt"));
        }
        if(wire.count){client.respond("{\"input_tokens\":"+to_string(ids.size())+"}");return;}
        if(tokenize){
            string tokens,strings;
            bool names=flag(req,"return_token_strs");
            for(auto id:ids){
                if(!tokens.empty()) tokens+=",";
                tokens+=to_string(id);
                if(names){
                    Text t;
                    t.emit=[](const string&){};
                    t.pending=tokenizer.tokens.at(id);
                    t.flush(true);
                    if(!strings.empty()) strings+=",";
                    strings+=json_quote(t.output);
                }
            }
            client.respond("{\"count\":"+to_string(ids.size())+",\"max_model_len\":16384,\"tokens\":["+tokens+
                "]"+(names?",\"token_strs\":["+strings+"]":"")+"}");
            return;
        }
        if(ids.empty() || ids.size()+opts.limit>16384) throw invalid_argument("Expected 1 to 16384 total tokens");
        bool return_ids=flag(req,"return_token_ids");
        if(return_ids && stream) throw invalid_argument("return_token_ids requires non-streaming output");
        string token_list;
        Text text;
        text.output=tool_prefix;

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
        if(wire.alternate()) wire.begin(id,int(ids.size()));
        else if(stream){
            client.stream();
            if(chat) client.event(choice(R"({"role":"assistant","content":""})","null")+"}");
        }
        text.emit=[&](const string& piece){
            if(wire.alternate()){if(!tools) wire.piece(piece);return;}
            if(stream && !tools) client.event(choice(chat?"{\"content\":"+json_quote(piece)+"}":json_quote(piece),"null")+"}");
        };
        mx::reset_peak_memory();
        Resources before;
        auto stats=generate(weights,ids,opts,[&](int token){
            if(return_ids) token_list+=(token_list.empty()?"":",")+to_string(token);
            text.pending+=tokenizer.tokens.at(token);

            return text.flush();
        },media.spans.empty()?nullptr:&media,flag(req,"cache_prompt",true)?&engine.prefix:nullptr);
        models.requests++;
        models.generated+=stats.generated;

        text.flush(true);
        Resources after;
        string finish=stats.stopped?"\"stop\"":"\"length\"";
        auto calls=calls_from(text.output,tools,id);
        if(required && calls.empty() && stats.stopped) throw invalid_argument("Model did not produce a valid tool call");
        if(!calls.empty()) finish="\"tool_calls\"";
        string usage="\"usage\":{\"prompt_tokens\":"+to_string(ids.size())+",\"completion_tokens\":"+
            to_string(stats.generated)+",\"total_tokens\":"+to_string(ids.size()+stats.generated)+"}";
        double rate=stats.generated>1?(stats.generated-1)/(stats.total-stats.ttft):0;
        string metrics="\"metrics\":{\"ttft_s\":"+to_string(stats.ttft)+",\"elapsed_s\":"+to_string(stats.total)+
            ",\"cached_tokens\":"+to_string(stats.cached)+
            ",\"ple_hot_rows\":"+to_string(stats.hot_hits)+",\"ple_prefetches\":"+to_string(stats.overlaps)+
            ",\"graph_captures\":"+to_string(stats.captures)+",\"graph_replays\":"+to_string(stats.replays)+
            ",\"fused_moe_layers\":"+to_string(stats.fused)+
            ",\"decode_tps\":"+to_string(rate)+",\"drafted\":"+to_string(stats.drafted)+
            ",\"accepted\":"+to_string(stats.accepted)+",\"mlx_peak_bytes\":"+to_string(mx::get_peak_memory())+
            ",\"footprint_end_bytes\":"+to_string(after.r.ri_phys_footprint)+
            ",\"cpu_ns\":"+to_string(after.cpu_ns-before.cpu_ns)+
            ",\"process_energy_nj\":"+(before.available && after.available && after.r.ri_energy_nj>=before.r.ri_energy_nj?to_string(after.r.ri_energy_nj-before.r.ri_energy_nj):"null")+"}";
        cerr<<"{"<<usage<<","<<metrics<<"}\n";
        if(wire.alternate()){
            if(tools) wire.piece(text.output);
            wire.finish(req,text.output,calls,int(ids.size()),stats.generated,stats.stopped);
            return;
        }
        if(stream){
            if(tools && !text.output.empty()) client.event(choice("{\"content\":"+json_quote(text.output)+"}","null")+"}");
            if(!calls.empty()) client.event(choice("{\"tool_calls\":"+call_list(calls,true)+"}","null")+"}");
            client.event(choice(chat?"{}":"\"\"",finish)+"}");
            if(include_usage) client.event(head+"],"+usage+","+metrics+"}");
            client.event("[DONE]");
        }else{
            auto content=chat?"{\"role\":\"assistant\",\"content\":"+json_quote(text.output)+"}":json_quote(text.output);
            if(!calls.empty()) content="{\"role\":\"assistant\",\"content\":"+
                (text.output.empty()?"null":json_quote(text.output))+",\"tool_calls\":"+call_list(calls)+"}";
            string optional_ids=return_ids?",\"token_ids\":["+token_list+"]":"";
            client.respond(choice(content,finish)+","+usage+","+metrics+optional_ids+"}");

        }
    }
};
