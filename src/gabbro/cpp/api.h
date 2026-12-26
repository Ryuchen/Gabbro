#pragma once
#include "http.h"
#include "decode.h"
#include "tokenizer.h"
#include <coroutine>
#include <libproc.h>
#include <sys/resource.h>

struct Resources {
    rusage_info_v6 r{};
    int64_t cpu_ns=0;
    bool available=false;
    string disk_fields(const Resources& before) const {
        if(!available || !before.available) return "";
        return ",\"disk_read_bytes\":"+to_string(r.ri_diskio_bytesread-before.r.ri_diskio_bytesread)+
            ",\"disk_write_bytes\":"+to_string(r.ri_diskio_byteswritten-before.r.ri_diskio_byteswritten);
    }
    Resources(){
        available=proc_pid_rusage(getpid(),RUSAGE_INFO_V6,(rusage_info_t*)&r)==0;
        struct rusage usage{};
        getrusage(RUSAGE_SELF,&usage);
        for(auto t:{usage.ru_utime,usage.ru_stime}) cpu_ns+=t.tv_sec*1000000000LL+t.tv_usec*1000;
    }

};


#include "features.h"
#include "integrations.h"
#include "audio_filter.h"
#include "structured.h"
#include "activity.h"
#include "usage.h"
#include "device.h"
#include "console.h"
#include "maintenance.h"
#include "global_settings.h"
#include "catalogue.h"
#include "search.h"
#include "upload.h"
#include "context_bench.h"
#include "ane_tuning.h"
#include "accuracy.h"

struct Inference {
    struct promise_type;
    using Handle=coroutine_handle<promise_type>;
    struct promise_type {
        PackedPrompt* prompt=nullptr;
        exception_ptr error;
        Inference get_return_object(){return Inference(Handle::from_promise(*this));}
        suspend_never initial_suspend() noexcept {return {};}
        suspend_always final_suspend() noexcept {return {};}
        suspend_always yield_value(PackedPrompt* row){prompt=row;return {};}
        void return_void(){}
        void unhandled_exception(){error=current_exception();}
    };
    Handle task;
    explicit Inference(Handle h):task(h){}
    Inference(Inference&& other) noexcept:task(exchange(other.task,{})){}
    ~Inference(){if(task) task.destroy();}
    void check() const {
        if(auto e=task.promise().error) rethrow_exception(e);
    }
};

struct Service {
    vector<pair<shared_ptr<Http>,Inference>> pending;
    bool pack_next=false;
    Depot depot;
    Maintenance maintenance;
    Uploads uploads;
    Desktop desktop;
    NativeState state;
    Console console;
    History history;
    Activity activity;
    ContextBench context_bench;
    AneTuning tuning;
    Accuracy accuracy;
    Integrations& links;
    deque<string> recent;
    StoredResponses store;
    Registry models;
    Sampling defaults;
    Sampling inference_defaults() const {
        auto opts=defaults;
        if(text_field(get(state.data.get(),"global"),"prefill_priority")=="speed")
            opts.chunk=max(opts.chunk,2048);
        return opts;
    }
    int64_t serial=0,log_count=0;
    Service(const string& path,Sampling opts,const map<string,string>& extra,AneMode mode,bool lazy,Integrations& services,const fs::path& directory,int port)
        :state((server_options.official?server_options.state_root:directory)/"state"/to_string(port),port,services.key),console{directory/"web"},history(state.directory),activity(state,directory.parent_path().parent_path()/"data/bench_corpora"),links(services),models(path,extra,mode,lazy),defaults(opts){
        defaults.draft_directory=directory;
        accuracy.data=directory/"eval-data";
        activity.job_control=[this](Http& c){
            if(c.path=="/admin/api/stats" && c.method=="GET"){
                console.stats(c,state,history,models,activity);return true;
            }
            if(tuning.route(c,activity,models,defaults)) return true;
            if(accuracy.route(c,activity,models,defaults)) return true;
            if(context_bench.route(c,activity,models,defaults)) return true;
            return false;
        };
        depot.root=server_options.dirs.empty()?directory/"models":fs::path(server_options.dirs.front());
        state.discover(models,depot);
        links.key=state.key();
        auto config=get(state.data.get(),"global");
        history.enabled=flag(config,"usage_history",true);
        GlobalSettings::read_runtime(defaults,config);
        defaults.depth=integer(config,"mtp_depth",defaults.depth,0,7);
        defaults.chunk=integer(config,"chunk",defaults.chunk,32,8192);
        defaults.adaptive=flag(config,"adaptive_mtp",defaults.adaptive);
        if(!lazy) models.load(state.primary(models));
    }
    void serve(Http& client){
        const bool queued=!Inbox::priority(client) && exchange(pack_next,false);
        if(server_options.headless&&!client.path.starts_with("/admin/api/")&&(client.path=="/"||client.path.starts_with("/admin")||client.path.starts_with("/chat")||client.path.starts_with("/static/"))){
            client.error("Not Found","404 Not Found");return;
        }
        if(server_options.official&&client.method=="GET"&&client.path=="/health"){
            client.respond("{\"status\":\"healthy\",\"version\":"+json_quote(native_version)+",\"default_model\":"+json_quote(state.primary(models))+"}");return;
        }
        if(!server_options.headless&&console.route(client,state)) return;
        if(state.auth(client)){links.key=state.key();return;}
        if(desktop.route(client,state)) return;
        if(client.path.starts_with("/admin/api/hf/") || client.path.starts_with("/admin/api/upload/")){
            if(client.hf_token.empty() && !state.key().empty())
                client.hf_token=text_field(get(state.data.get(),"global"),"hf_token");
            if(client.path=="/admin/api/upload/start" && state.key().empty()){
                client.error("Configure a primary key before uploading","403 Forbidden");return;
            }
            if(uploads.route(client,models,maintenance,activity.incoming)) return;
            if(client.method=="DELETE" && client.path.starts_with("/admin/api/hf/models/") &&
               uploads.busy(client.path.substr(client.path.rfind('/')+1))){
                client.error("Upload still running","409 Conflict");return;
            }
        }
        if(client.path=="/admin/api/server/restart" && client.method=="POST"){
            if(uploads.busy()){client.error("Upload still running","409 Conflict");return;}
            maintenance.restart(client,depot);return;
        }
        if(client.path=="/v1/models" || client.path=="/admin/api/models" || client.path=="/admin/api/hf/models"){
            state.discover(models,depot);
        }
        if(Catalogue::remove(client,models,depot,state)) return;
        if(client.method=="GET" && (client.path.starts_with("/admin/api/hf/") || client.path.starts_with("/admin/api/ms/")) &&
           (client.path.ends_with("/search") || client.path.ends_with("/recommended"))){
            maintenance.submit(activity.incoming,[query=Catalogue{client.params,client.hf_token,client.path.starts_with("/admin/api/hf/")},
                recommended=client.path.ends_with("/recommended")]() mutable {return query.list(recommended);});
            return;
        }
        if(client.path=="/admin/api/bench/start" && client.method=="POST"){
            activity.benchmark(client,models,inference_defaults());return;
        }
        if(activity.route(client)) return;
        if(state.route(client,models,depot) || depot.route(client)) return;
        if(client.method=="GET" && (client.path=="/v1/mcp/tools" || client.path=="/v1/mcp/servers")){
            links.catalogue(client,client.path.ends_with("/servers"));return;
        }
        if(client.method=="POST" && client.path=="/v1/mcp/execute"){
            links.execute(client,client.parse().get());return;
        }
        if(client.method=="POST" && (client.path=="/v1/web/search" || client.path=="/admin/api/web-search/test")){
            maintenance.submit(activity.incoming,[search=Search(client,state,links)]{return search.run();});return;
        }
        if(client.method=="POST" && client.path=="/v1/web/fetch"){
            links.web(client,client.parse().get());return;
        }
        if(client.path=="/admin/api/grammar/parsers" && client.method=="GET"){
            // No selectable external reasoning parsers in the native engine.
            client.respond("[]");return;
        }
        if(client.path=="/admin/api/device-info" && client.method=="GET"){
            client.respond(device_info_json());return;
        }
        if(client.path=="/admin/api/cache/probe" && client.method=="POST"){
            auto doc=client.parse();
            auto id=str(get(doc.get(),"model_id"));
            if(models.aliases.contains(id)) id=models.aliases.at(id);
            if(!models.paths.contains(id)){client.error("Unknown model","404 Not Found");return;}
            auto head="{\"model_id\":"+json_quote(id);
            if(models.active!=id){client.respond(head+",\"model_loaded\":false}");return;}
            auto& engine=*models.current;
            auto tokens=engine.tokenizer.chat(get(doc.get(),"messages"),flag(doc.get(),"enable_thinking"),
                                              nullptr,get(doc.get(),"tools"));
            auto& cache=engine.prefix;
            bool mtp=integer(doc.get(),"mtp_depth",defaults.depth,0,7)>0;
            size_t hot=cache.probe(tokens,mtp),disk=cache.disk_probe(tokens,mtp);
            client.respond(head+",\"model_loaded\":true,\"total_tokens\":"+to_string(tokens.size())+
                ",\"block_size\":1,\"total_blocks\":"+to_string(tokens.size())+
                ",\"ram_snapshots\":"+to_string(cache.lru.size())+",\"ram_snapshot_bytes\":"+to_string(cache.bytes)+
                ",\"blocks_ssd_hot\":"+to_string(hot)+",\"blocks_ssd_disk\":"+to_string(disk)+",\"ssd_hit_tokens\":"+to_string(disk)+",\"ram_prefix_tokens\":"+to_string(hot)+
                ",\"blocks_cold\":"+to_string(tokens.size()-max(hot,disk))+",\"cold_tokens\":"+to_string(tokens.size()-max(hot,disk))+"}");
            return;
        }
        if(client.path=="/admin/api/usage" && client.method=="GET"){
            history.query(client,recent);return;
        }
        if(client.path=="/admin/api/stats/clear" && client.method=="POST"){
            history.session.clear();
            models.requests=models.generated=0;
            client.respond(R"({"status":"ok","cleared":true})");return;
        }
        if(client.path=="/admin/api/stats/clear-alltime" && client.method=="POST"){
            history.clear_lifetime();
            client.respond(R"({"status":"ok"})");return;
        }
        if(client.path=="/admin/api/logs" && client.method=="GET"){
            if(!client.params["file"].empty() && client.params["file"]!="inference" && client.params["file"]!="server.log")
                throw invalid_argument("Only the recent inference log is available");
            auto limit=client.params["lines"];
            size_t count=100;
            if(!limit.empty()){
                auto result=from_chars(limit.data(),limit.data()+limit.size(),count);
                if(result.ec!=errc{} || result.ptr!=limit.data()+limit.size() || count>10000)
                    throw invalid_argument("Invalid line count");
            }
            string logs;
            for(size_t i=recent.size()-min(recent.size(),count);i<recent.size();i++){
                auto row=own(json_tokener_parse(recent[i].c_str()));
                auto stamp=History::local(json_object_get_int64(get(row.get(),"created")),"%Y-%m-%d %H:%M:%S");
                logs+=stamp+",000 - gabbro.inference - INFO - "+recent[i]+"\n";
            }
            client.respond("{\"log_file\":\"inference\",\"available_files\":[\"inference\"],\"total_lines\":"+
                           to_string(log_count)+",\"logs\":"+json_quote(logs)+"}");
            return;
        }
        if(client.path=="/admin/api/global-settings/defaults" && client.method=="GET"){
            client.respond(GlobalSettings::initial());
            return;
        }
        if(client.path=="/admin/api/global-settings"){
            GlobalSettings settings{state,desktop,defaults,history.enabled};
            if(client.method=="POST"){
                auto changes=settings.update(client.parse().get(),models,depot);
                if(!defaults.dflash && models.current) models.current->flash.reset();
                if(changes.key_changed){state.sessions.clear();links.key=state.key();}
                if(!history.enabled) recent.clear();
                if(changes.index) models.install(std::move(*changes.index));
            }else if(client.method!="GET") throw invalid_argument("Expected GET or POST");
            client.respond(settings.describe(depot.root));
            return;
        }
        if(client.method=="POST" && client.path=="/v1/audio/process"){
            filter_audio(client);return;
        }
        if(client.method=="GET" && client.path=="/v1/audio/voices"){
            string voices;
            for(auto& v:system_voices()){
                if(!voices.empty()) voices+=",";
                voices+="{\"id\":"+json_quote(v.id)+",\"name\":"+json_quote(v.name)+",\"language\":"+json_quote(v.language)+"}";
            }
            client.respond("{\"voices\":["+voices+"]}");
            return;
        }
        if(models.route(client) || store.route(client)) return;
        auto job=infer(client,queued);
        job.check();
        if(!job.task.done()) pending.emplace_back(activity.incoming,std::move(job));
    }
    Inference infer(Http& client,bool queued){
        ResponseProtocol wire(client,store);
        bool decision=client.path=="/v1/decisions" || client.path=="/v1/systemone";
        bool chat=wire.alternate() || client.path=="/v1/chat/completions";
        bool tokenize=client.path=="/v1/tokenize" || client.path=="/tokenize";
        bool detokenize=client.path=="/v1/detokenize" || client.path=="/detokenize";
        if(client.method!="POST" || (client.path!="/v1/audio/speech" && !decision && !chat && !tokenize && !detokenize && client.path!="/v1/completions" &&
           client.path!="/v1/embeddings" && client.path!="/v1/rerank")){
            client.error("Unsupported endpoint","404 Not Found");co_return;
        }
        auto root=client.parse();
        J req=root.get();
        if(client.path=="/v1/audio/speech"){
            string format=get(req,"response_format")?str(get(req,"response_format")):"wav";
            if(format!="wav" && format!="pcm") throw invalid_argument("Expected wav or pcm");
            auto data=synthesize(str(get(req,"input")),get(req,"voice")?str(get(req,"voice")):"",
                                 get(req,"language")?str(get(req,"language")):"zh-CN",
                                 real_option(req,"speed",1,.25,4),format=="wav");
            client.binary(data,"audio/"+format);
            co_return;
        }
        string model_id=get(req,"model")?str(get(req,"model")):state.primary(models);
        if(client.path=="/v1/messages" && model_id.starts_with("claude-")){
            auto config=get(get(state.data.get(),"global"),"claude_code");
            for(string family:{"opus","sonnet","haiku"}) if(model_id.find(family)!=string::npos){
                auto assigned=text_field(config,family+"_model");
                if(!assigned.empty()) model_id=assigned;
                break;
            }
        }
        auto base_id=state.resolve(models,model_id,req);
        if(!models.paths.contains(base_id)){client.error("Unknown model","404 Not Found");co_return;}
        if(wire.alternate()) wire.prepare(req,model_id);
        const bool same_model=base_id==models.active;
        bool switch_model=!pending.empty() && !same_model;
        if(switch_model) co_yield nullptr;
        auto& engine=models.load(base_id);
        auto& tokenizer=engine.tokenizer;
        auto& weights=engine.weights;
        if(decision){Readout{engine}.decisions(client,req,model_id,client.path=="/v1/systemone");co_return;}
        if(client.path=="/v1/embeddings"){Readout{engine}.embeddings(client,req,model_id);co_return;}
        if(client.path=="/v1/rerank"){Readout{engine}.rerank(client,req,model_id);co_return;}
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
            co_return;
        }
        for(auto field:{"functions","suffix","best_of"})
            if(get(req,field)) throw invalid_argument(string("Unsupported option ")+field);

        integer(req,"n",1,1,1);
        Sampling opts=inference_defaults();
        if(auto mode=get(req,"burst_decode_mode")) opts.burst_seconds=Sampling::burst_limit(str(mode));
        opts.store_prefix=client.cache_write;
        int bits=integer(req,"kv_cache_bits",16,8,16);
        if(bits!=8 && bits!=16) throw invalid_argument("Expected kv_cache_bits 8 or 16");
        opts.packed_kv=bits==8;
        auto strategy=get(req,"mtp_strategy")?str(get(req,"mtp_strategy")):defaults.strategy;
        if(strategy!="default" && strategy!="cost") throw invalid_argument("Invalid mtp_strategy");
        opts.strategy=strategy;
        opts.dmtp=flag(req,"dmtp_enabled");
        opts.dflash=flag(req,"dflash_enabled",!opts.dmtp && defaults.dflash);
        if(opts.dmtp && opts.dflash) throw invalid_argument("Choose either DMTP or DFlash2");
        opts.depth=integer(req,"mtp_depth",opts.dmtp?7:defaults.depth,opts.dmtp?2:0,7);
        opts.mtp_sampling=NativeState::mtp_sampling(req,defaults.mtp_sampling);
        opts.adaptive=flag(req,"adaptive_mtp",defaults.adaptive);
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
                if(parsed.ec!=errc{} || parsed.ptr!=end || token<0 || token>=int(tokenizer.tokens.size()) || !value)
                    throw invalid_argument("Invalid logit_bias token");
                opts.bias.emplace(token,real_option(bias,key,0,-100,100));
            }
        }
        opts.top_k=integer(req,"top_k",0,0,int(tokenizer.tokens.size()));
        if(get(req,"seed")) opts.rng.seed(integer(req,"seed",0,0,INT_MAX));
        else opts.rng.seed(random_device{}());
        bool stream=flag(req,"stream");
        bool include_usage=flag(get(req,"stream_options"),"include_usage");
        optional<JsonOutput> grammar;
        auto format=get(req,"response_format");
        if(format && str(get(format,"type"))!="text"){
            if(tools || opts.temperature || get(req,"stop") || flag(req,"enable_thinking") ||
               flag(get(req,"chat_template_kwargs"),"enable_thinking"))
                throw invalid_argument("Structured output requires greedy generation without tools, thinking or stop");
            if(opts.dflash || opts.dmtp) throw invalid_argument("External drafts cannot verify structured output");
            grammar.emplace(tokenizer,format);
            opts.constrain=[&](const float* p,int n){return grammar->choose(p,n);};
        }
        Logprobs probs{tokenizer,integer(req,"top_logprobs",0,0,20),{}};
        if(flag(req,"logprobs")){
            if(stream || !chat || wire.alternate() || tools || get(req,"stop"))
                throw invalid_argument("Logprobs require non-streaming chat without tools or stop");
            opts.report=[&](const float* p,int n,int id){probs.add(p,n,id);};
        }
        Vision media(weights);
        vector<int> ids;
        if(chat || (tokenize && get(req,"messages"))){
            auto kwargs=get(req,"chat_template_kwargs");
            bool thinking=flag(kwargs,"enable_thinking",flag(req,"enable_thinking"));
            int budget=integer(req,"thinking_budget_tokens",defaults.thinking_default,-1,8192);
            if(thinking && flag(req,"add_generation_prompt",true) && flag(req,"thinking_budget_enabled",budget>=0))
                opts.thinking_budget=budget<0?-1:min(budget,max(0,opts.limit-2));
            ids=tokenizer.chat(get(req,"messages"),thinking,&media,tools,flag(req,"add_generation_prompt",true));
            if(required){
                if(thinking) throw invalid_argument("Forced tools require thinking off");
                ids.push_back(tokenizer.tool_begin);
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
        if(wire.count){client.respond("{\"input_tokens\":"+to_string(ids.size())+"}");co_return;}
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
            client.respond("{\"count\":"+to_string(ids.size())+",\"max_model_len\":"+to_string(weights.context)+",\"tokens\":["+tokens+
                "]"+(names?",\"token_strs\":["+strings+"]":"")+"}");
            co_return;
        }
        auto global=integer(get(get(state.data.get(),"global"),"sampling"),"max_context_window",
                            Weights::max_context,1,Weights::max_context);
        int context=min(weights.context,integer(state.settings(base_id),"max_context_window",global,1,Weights::max_context));
        if(ids.empty() || ids.size()+opts.limit>size_t(context))
            throw invalid_argument("Expected 1 to "+to_string(context)+" total tokens");
        bool return_ids=flag(req,"return_token_ids");
        if(opts.dmtp && ids.size()+opts.limit>262144) throw invalid_argument("DMTP supports up to 262144 tokens");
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
        auto prefix=client.cache_read && server_options.cache && flag(req,"cache_prompt",true)?&engine.prefix:nullptr;
        PackedPrompt row{ids,opts,opts.packed_kv?nullptr:prefix,{},{}};
        bool candidate=same_model && !wire.alternate() && media.spans.empty() && !opts.dmtp && !opts.dflash &&
            ids.size()>2 && weights.adapters.empty() && opts.chunk<=2048 &&
            (!pending.empty() || (queued && activity.inbox.waiting())) && row.cold();
        if(candidate) co_yield &row;
        else if(!switch_model && !pending.empty()) co_yield nullptr;
        engine.prepare_draft(opts);
        activity.current=Activity::Active{model_id,id,ids.size()};
        activity.decode={};
        opts.live=&activity.decode;

        string kind=chat?(stream?"chat.completion.chunk":"chat.completion"):"text_completion";
        string head="{\"id\":"+json_quote(id)+",\"object\":"+json_quote(kind)+",\"created\":"+
            to_string(time(nullptr))+",\"model\":"+json_quote(model_id)+",\"choices\":[";
        auto choice=[&](string content,string finish){
            string item=chat?(stream?"\"delta\":":"\"message\":")+content:"\"text\":"+content;
            if(opts.report) item+=",\"logprobs\":{\"content\":["+probs.entries+"]}";
            return head+"{\"index\":0,"+item+",\"finish_reason\":"+finish+"}]";
        };
        if(wire.alternate()) wire.begin(id,int(ids.size()));
        else if(stream){
            client.stream();
            if(chat) client.event(choice(R"({"role":"assistant","content":""})","null")+"}");
        }
        auto heartbeat=Clock::now();
        opts.poll=[&]{
            activity.pump();
            if(stream&&client.started&&server_options.keepalive!="off"&&seconds(heartbeat)>=15){
                if(server_options.keepalive=="comment")client.send_all(": keep-alive\n\n");
                else if(!wire.alternate())client.event(choice(chat?"{}":"\"\"","null")+"}");
                else client.send_all(": keep-alive\n\n");
                heartbeat=Clock::now();
            }
        };
        text.emit=[&](const string& piece){
            heartbeat=Clock::now();
            if(wire.alternate()){if(!tools) wire.piece(piece);return;}
            if(stream && !tools) client.event(choice(chat?"{\"content\":"+json_quote(piece)+"}":json_quote(piece),"null")+"}");
        };
        gbr::reset_peak_memory();
        Resources before;
        auto before_ane=engine.usage();
        auto stats=generate(weights,ids,opts,[&](int token){
            activity.current->generated++;
            if(return_ids) token_list+=(token_list.empty()?"":",")+to_string(token);
            text.pending+=tokenizer.tokens.at(token);

            return text.flush();
        },media.spans.empty()?nullptr:&media,prefix,engine.projection.get(),row.state?&row:nullptr);
        models.requests++;
        models.generated+=stats.generated;
        history.count(base_id,ids.size(),stats);

        text.flush(true);
        Resources after;
        string finish=stats.stopped?"\"stop\"":"\"length\"";
        auto calls=calls_from(text.output,tools,id);
        if(required && calls.empty() && stats.stopped) throw invalid_argument("Model did not produce a valid tool call");
        if(!calls.empty()) finish="\"tool_calls\"";
        const int uncached=max(0,int(ids.size())-stats.cached);
        const double decode_seconds=max(0.,stats.total-stats.ttft);
        // Keep the native inter-token metric. The official WebUI reads the
        // full completion count and timing fields from usage on the last chunk.
        double rate=stats.generated>1 && decode_seconds>0?(stats.generated-1)/decode_seconds:0;
        string usage="\"usage\":{\"prompt_tokens\":"+to_string(ids.size())+",\"completion_tokens\":"+
            to_string(stats.generated)+",\"total_tokens\":"+to_string(ids.size()+stats.generated)+
            ",\"prompt_tokens_details\":{\"cached_tokens\":"+to_string(stats.cached)+"}"+
            ",\"time_to_first_token\":"+to_string(stats.ttft)+",\"prompt_eval_duration\":"+to_string(stats.ttft)+
            ",\"generation_duration\":"+to_string(decode_seconds)+
            ",\"prompt_tokens_per_second\":"+(stats.ttft>0?to_string(uncached/stats.ttft):"null")+
            ",\"generation_tokens_per_second\":"+(decode_seconds>0?to_string(stats.generated/decode_seconds):"null")+"}";
        string metrics="\"metrics\":{\"ttft_s\":"+to_string(stats.ttft)+",\"elapsed_s\":"+to_string(stats.total)+
            ","+engine.usage().fields(before_ane)+
            ",\"packed_prefill_requests\":"+to_string(row.requests)+",\"packed_prefill_tokens\":"+to_string(row.tokens)+
            ",\"cached_tokens\":"+to_string(stats.cached)+
            ",\"ple_hot_rows\":"+to_string(stats.hot_hits)+",\"ple_prefetches\":"+to_string(stats.overlaps)+
            ",\"graph_captures\":"+to_string(stats.captures)+",\"graph_replays\":"+to_string(stats.replays)+
            ",\"qsa_radix_rows\":"+to_string(stats.radix_rows)+
            ",\"lookup_drafted\":"+to_string(stats.lookup_drafted)+",\"lookup_accepted\":"+to_string(stats.lookup_accepted)+
            ",\"fused_moe_layers\":"+to_string(stats.fused)+
            ",\"decode_tps\":"+to_string(rate)+","+stats.timing_fields()+",\"mlx_peak_bytes\":"+to_string(gbr::get_peak_memory())+
            ",\"footprint_end_bytes\":"+to_string(after.r.ri_phys_footprint)+
            ",\"cpu_ns\":"+to_string(after.cpu_ns-before.cpu_ns)+after.disk_fields(before)+
            ",\"process_energy_nj\":"+(before.available && after.available && after.r.ri_energy_nj>=before.r.ri_energy_nj?to_string(after.r.ri_energy_nj-before.r.ri_energy_nj):"null")+"}";
        if(history.enabled){
            bool measured=before.available && after.available && after.r.ri_energy_nj>=before.r.ri_energy_nj;
            history.record(base_id,ids.size(),stats,measured?(after.r.ri_energy_nj-before.r.ri_energy_nj)/1e9:-1,
                           (after.cpu_ns-before.cpu_ns)/1e9);
            recent.push_back("{\"model\":"+json_quote(base_id)+",\"created\":"+to_string(time(nullptr))+","+usage+","+metrics+"}");
            log_count++;
            if(recent.size()>10000) recent.pop_front();
        }
        cerr<<"{"<<usage<<","<<metrics<<"}\n";
        if(wire.alternate()){
            if(tools) wire.piece(text.output);
            wire.finish(req,text.output,calls,int(ids.size()),stats.generated,stats.stopped);
            co_return;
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
        pack_next=activity.inbox.waiting()>0;
    }
};
