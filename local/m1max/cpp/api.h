#pragma once
#include "http.h"
#include "decode.h"
#include "tokenizer.h"
#include <libproc.h>
#include <sys/resource.h>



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
#include "realtime.h"
#include "structured.h"
#include "convert.h"
#include "usage.h"
#include "device.h"
#include "console.h"
#include "maintenance.h"
#include "desktop.h"
#include "recommend.h"
#include "nodes.h"
#include "recipes.h"
#include "search.h"
#include "upload.h"
#include "context_bench.h"
#include "ane_tuning.h"
#include "accuracy.h"

struct Service {
    Depot depot;
    Maintenance maintenance;
    Uploads uploads;
    Desktop desktop;
    NativeNodes nodes;
    Converter converter;
    NativeState state;
    Console console;
    History history;
    Activity activity;
    ContextBench context_bench;
    AneTuning tuning;
    Accuracy accuracy;
    Speech speech;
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
        :state((server_options.official?server_options.state_root:directory)/"state"/to_string(port),port,services.key),console{directory/"web"},history(state.directory),activity(state,directory.parent_path().parent_path()/"omlx/admin/bench_corpora"),links(services),models(path,extra,mode,lazy),defaults(opts){
        accuracy.data=directory/"eval-data";
        activity.job_control=[this](Http& c){
            if(c.path=="/admin/api/stats" && c.method=="GET"){
                console.stats(c,state,history,models,activity);return true;
            }
            if(tuning.route(c,activity,models,defaults)) return true;
            if(accuracy.route(c,activity,models,defaults)) return true;
            if(context_bench.route(c,activity,models,defaults)) return true;
            return converter.control(c);
        };
        depot.root=server_options.dirs.empty()?directory/"models":fs::path(server_options.dirs.front());
        state.discover(models,depot);
        links.key=state.key();
        auto config=get(state.data.get(),"global");
        history.enabled=flag(config,"usage_history",true);
        defaults.depth=integer(config,"mtp_depth",defaults.depth,0,3);
        defaults.chunk=integer(config,"chunk",defaults.chunk,32,8192);
        defaults.adaptive=flag(config,"adaptive_mtp",defaults.adaptive);
        for(auto& [id,port]:links.peers) if(models.paths.contains(id)) throw invalid_argument("Duplicate worker model");
        models.peers=links.peers;
        state.refresh(models);
        if(!lazy) models.load(state.primary(models));
    }
    void serve(Http& client){
        if(server_options.headless&&!client.path.starts_with("/admin/api/")&&(client.path=="/"||client.path.starts_with("/admin")||client.path.starts_with("/chat")||client.path.starts_with("/static/"))){
            client.error("Not Found","404 Not Found");return;
        }
        if(server_options.official&&client.method=="GET"&&client.path=="/health"){
            client.respond("{\"status\":\"healthy\",\"version\":"+json_quote(native_version)+",\"default_model\":"+json_quote(state.primary(models))+"}");return;
        }
        if(!server_options.headless&&console.route(client,state)) return;
#ifdef NATIVE_SPEECH
        bool transcription=client.path=="/v1/audio/transcriptions/realtime";
        if(client.method=="GET" && (transcription || client.path=="/v1/realtime" || client.path.starts_with("/v1/realtime?model="))){
            if(!transcription && !state.is_admin(client) && !get(get(state.data.get(),"subkeys"),client.credential)){
                client.error("Authentication required","401 Unauthorized");return;
            }
            if(!filesystem::is_regular_file(speech.path)){client.error("No speech model","503 Service Unavailable");return;}
            WebSocket socket(client);
            try{
                if(transcription) transcribe_socket(socket,speech,state.is_admin(client)?string{}:links.key);
                else voice_socket(socket,speech,models,defaults);
            }catch(const exception& e){
                socket.send("{\"type\":\"error\",\"detail\":"+json_quote(e.what())+"}");
                socket.send(string("\x03\xf3",2),8);
            }
            return;
        }
#endif
        if(state.auth(client)){links.key=state.key();return;}
        if(nodes.route(client,state,models,maintenance,activity.incoming)) return;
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
        if(client.path=="/admin/api/update-check" && client.method=="GET"){
            maintenance.submit(activity.incoming,[this]{return maintenance.releases();});return;
        }
        if(client.path=="/admin/api/presets/refresh" && client.method=="POST"){
            maintenance.submit(activity.incoming,[]{
                return dump(Transfer::meta("https://omlx.ai/assets/omlx_preset.json").get());
            });return;
        }
        if(client.path=="/v1/models" || client.path=="/admin/api/models" || client.path=="/admin/api/hf/models"){
            state.discover(models,depot);
        }
        if(Recipes::route(client,state,models,maintenance,activity.incoming)) return;
        if(client.method=="GET" && client.path=="/admin/api/hf/recommendations"){
            maintenance.submit(activity.incoming,[dir=depot.root,limit=mx::get_memory_limit()]{
                return Recommendations::list(dir,limit);
            });
            return;
        }
        if(Catalogue::remove(client,models,depot,state)) return;
        if(client.method=="GET" && (client.path.starts_with("/admin/api/hf/") || client.path.starts_with("/admin/api/ms/")) &&
           (client.path.ends_with("/search") || client.path.ends_with("/recommended"))){
            maintenance.submit(activity.incoming,[query=Catalogue{client.params,client.hf_token,client.path.starts_with("/admin/api/hf/")},
                recommended=client.path.ends_with("/recommended")]() mutable {return query.list(recommended);});
            return;
        }
        if(converter.route(client,models,depot,activity)) return;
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
            bool mtp=!engine.weights.dense && integer(doc.get(),"mtp_depth",defaults.depth,0,3)>0;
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
                logs+=stamp+",000 - omlx.inference - INFO - "+recent[i]+"\n";
            }
            client.respond("{\"log_file\":\"inference\",\"available_files\":[\"inference\"],\"total_lines\":"+
                           to_string(log_count)+",\"logs\":"+json_quote(logs)+"}");
            return;
        }
        if(client.path=="/admin/api/global-settings/defaults" && client.method=="GET"){
            Sampling values;
            client.respond("{\"chunk\":"+to_string(values.chunk)+",\"mtp_depth\":"+to_string(values.depth)+
                           ",\"adaptive_mtp\":"+(values.adaptive?"true":"false")+
                           R"(,"usage":{"usage_history":true},"sampling":{"max_context_window":65536,"max_tokens":128,"temperature":0,"top_p":1,"top_k":0,"repetition_penalty":1},)"
                           R"("server":{},"model":{},"memory":{},"scheduler":{"prefill_priority":"context"},"cache":{},"mcp":{},"huggingface":{},"network":{},"auth":{},"idle_timeout":{"idle_timeout_seconds":null},"logging":{},"ui":{"language":"zh"}})");
            return;
        }
        if(client.path=="/admin/api/global-settings"){
            if(client.method=="POST"){
                auto root=client.parse();
                auto value=defaults;
                value.chunk=integer(root.get(),"chunk",value.chunk,32,8192);
                value.depth=integer(root.get(),"mtp_depth",value.depth,0,3);
                value.adaptive=flag(root.get(),"adaptive_mtp",value.adaptive);
                auto next=copy_json(state.data.get());
                auto updated=get(next.get(),"global");
                set_json(updated,"chunk",to_string(value.chunk));
                set_json(updated,"mtp_depth",to_string(value.depth));
                set_json(updated,"adaptive_mtp",value.adaptive?"true":"false");
                auto enabled=flag(root.get(),"usage_history",flag(get(root.get(),"usage"),"usage_history",history.enabled));
                set_json(updated,"usage_history",enabled?"true":"false");
                auto lang=text_field(root.get(),"ui_language",Console::locale(state));
                if(!Console::language(lang)) throw invalid_argument("Unsupported language");
                set_json(updated,"language",json_quote(lang));
                for(auto name:{"dashboard_layout","custom_theme"}){
                    J field=nullptr;
                    if(!json_object_object_get_ex(root.get(),(string("ui_")+name).c_str(),&field)) continue;
                    if(field && (!json_object_is_type(field,json_type_object) || dump(field).size()>65536))
                        throw invalid_argument("Expected UI preferences object");
                    if(field) put(updated,name,field);
                    else json_object_object_del(updated,name);
                }
                if(auto token=get(root.get(),"hf_token")){
                    auto text=str(token);
                    if(text.empty()) json_object_object_del(updated,"hf_token");
                    else{
                        if(state.key().empty()) throw invalid_argument("Configure a primary key before saving a provider token");
                        NativeState::validate_key(text);
                        put(updated,"hf_token",token);
                    }
                }
                J ttl=nullptr;
                if(json_object_object_get_ex(root.get(),"idle_timeout_seconds",&ttl)){
                    if(ttl){
                        integer(root.get(),"idle_timeout_seconds",0,1,31536000);
                        put(updated,"idle_timeout_seconds",ttl);
                    }else json_object_object_del(updated,"idle_timeout_seconds");
                }
                bool rescan=false;
                if(auto dirs=get(root.get(),"model_dirs")){
                    if(!json_object_is_type(dirs,json_type_array) || !length(dirs) || length(dirs)>32)
                        throw invalid_argument("Expected one to 32 model directories");
                    for(size_t i=0;i<length(dirs);i++){
                        auto dir=str(element(dirs,i));
                        if(!fs::path(dir).is_absolute() || dir.find('\0')!=string::npos || !fs::is_directory(dir))
                            throw invalid_argument("Expected an existing absolute model directory");
                    }
                    rescan=true;
                    put(updated,"model_dirs",dirs);
                }
                if(auto field=get(root.get(),"prefill_priority")){
                    string mode=str(field);
                    if(mode!="context" && mode!="speed") throw invalid_argument("Unknown prefill priority");
                    put(updated,"prefill_priority",field);
                }
                auto claude=object_at(updated,"claude_code");
                auto integrations=object_at(updated,"integrations");
                json_object_object_foreach(root.get(),field,entry){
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
                    if(auto field=get(root.get(),string("sampling_")+k)) put(sample,k,field);
                }
                NativeState::validate(sample);
                bool change_key=get(root.get(),"api_key");
                if(change_key){
                    if(!state.external_key.empty()) throw invalid_argument("Key managed by --key-file");
                    auto key=str(get(root.get(),"api_key"));
                    NativeState::validate_key(key);
                    if(get(get(next.get(),"subkeys"),key)) throw invalid_argument("Duplicate key");
                    put(next.get(),"api_key",get(root.get(),"api_key"));
                }
                if(get(root.get(),"claude_code_desktop_enabled") &&
                   flag(claude,"desktop_enabled")!=flag(get(get(state.data.get(),"global"),"claude_code"),"desktop_enabled")){
                    if(change_key) throw invalid_argument("Change the key and Desktop integration separately");
                    if(desktop.home.empty() || state.key().empty()) throw invalid_argument("Desktop integration requires a configured home and key");
                    desktop.configure(flag(claude,"desktop_enabled"),state.port,state.key());
                }
                state.commit(std::move(next));
                if(rescan) state.discover(models,depot);
                if(change_key){state.sessions.clear();links.key=state.key();}
                history.enabled=enabled;
                if(!enabled) recent.clear();
                defaults=value;
            }else if(client.method!="GET") throw invalid_argument("Expected GET or POST");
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
            else set_json(model,"model_dirs","["+json_quote(depot.root.string())+"]");
            set_json(model,"single_model_mode","true");
            auto idle=object_at(settings.get(),"idle_timeout");
            put(idle,"idle_timeout_seconds",get(config,"idle_timeout_seconds"));
            auto scheduler=object_at(settings.get(),"scheduler");
            set_json(scheduler,"max_concurrent_requests","1");
            set_json(scheduler,"chunked_prefill","true");
            set_json(scheduler,"prefill_priority",json_quote(text_field(config,"prefill_priority","context")));
            auto system=object_at(settings.get(),"system");
            uint64_t bytes=0;
            size_t len=sizeof bytes;
            sysctlbyname("hw.memsize",&bytes,&len,nullptr,0);
            set_json(system,"total_memory_bytes",to_string(bytes));
            set_json(system,"ssd_total_bytes",to_string(fs::space(state.directory).capacity));
            auto sampling=object_at(settings.get(),"sampling");
            for(auto [k,v]:map<string,string>{{"max_tokens","128"},{"max_context_window","65536"},
                    {"temperature","0"},{"top_p","1"},{"top_k","0"},{"repetition_penalty","1"}}){
                auto field=get(get(config,"sampling"),k);
                set_json(sampling,k.c_str(),field?dump(field):v);
            }
            set_json(settings.get(),"success","true");
            set_json(settings.get(),"chunk",to_string(defaults.chunk));
            set_json(settings.get(),"mtp_depth",to_string(defaults.depth));
            set_json(settings.get(),"adaptive_mtp",defaults.adaptive?"true":"false");
            set_json(object_at(settings.get(),"usage"),"usage_history",history.enabled?"true":"false");
            client.respond(dump(settings.get()));
            return;
        }
        if(client.method=="POST" && (client.path=="/v1/audio/transcriptions" || client.path=="/v1/audio/process")){
            speech.route(client);return;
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
        Protocol wire(client,store);
        bool decision=client.path=="/v1/decisions" || client.path=="/v1/systemone";
        bool chat=wire.alternate() || client.path=="/v1/chat/completions";
        bool tokenize=client.path=="/v1/tokenize" || client.path=="/tokenize";
        bool detokenize=client.path=="/v1/detokenize" || client.path=="/detokenize";
        if(client.method!="POST" || (client.path!="/v1/audio/speech" && !decision && !chat && !tokenize && !detokenize && client.path!="/v1/completions" &&
           client.path!="/v1/embeddings" && client.path!="/v1/rerank")){
            client.error("Unsupported endpoint","404 Not Found");return;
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
            return;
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
        if(links.peers.contains(model_id)){forward_request(client,links.peers.at(model_id));return;}
        auto base_id=state.resolve(models,model_id,req);
        if(!models.paths.contains(base_id)){client.error("Unknown model","404 Not Found");return;}
        if(wire.alternate()) wire.prepare(req,model_id);
        auto& engine=models.load(base_id);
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
        for(auto field:{"functions","suffix","best_of"})
            if(get(req,field)) throw invalid_argument(string("Unsupported option ")+field);

        integer(req,"n",1,1,1);
        Sampling opts=inference_defaults();
        opts.store_prefix=client.cache_write;
        auto strategy=get(req,"mtp_strategy")?str(get(req,"mtp_strategy")):"default";
        if(strategy!="default" && strategy!="cost") throw invalid_argument("Invalid mtp_strategy");
        opts.cost_aware=strategy=="cost";
        opts.depth=integer(req,"mtp_depth",defaults.depth,0,3);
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
#ifdef NATIVE_SPEECH
            auto messages=get(req,"messages");
            for(size_t i=0;i<length(messages);i++){
                auto parts=get(element(messages,i),"content");
                if(!json_object_is_type(parts,json_type_array)) continue;
                for(size_t k=0;k<length(parts);k++){
                    auto part=element(parts,k);
                    if(str(get(part,"type"))!="input_audio") continue;
                    if(!filesystem::is_regular_file(speech.path)) throw invalid_argument("No speech model");
                    auto audio=get(part,"input_audio");
                    auto bytes=Tokenizer::unbase64(str(get(audio,"data")));
                    auto lang=get(audio,"language");
                    auto text=speech.recognize(read_audio(bytes),lang?str(lang):"auto","");
                    set_json(part,"type","\"text\"");
                    set_json(part,"text",json_quote(text));
                    json_object_object_del(part,"input_audio");
                }
            }
#endif
            auto kwargs=get(req,"chat_template_kwargs");
            bool thinking=flag(kwargs,"enable_thinking",flag(req,"enable_thinking"));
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
            client.respond("{\"count\":"+to_string(ids.size())+",\"max_model_len\":"+to_string(weights.context)+",\"tokens\":["+tokens+
                "]"+(names?",\"token_strs\":["+strings+"]":"")+"}");
            return;
        }
        auto global=integer(get(get(state.data.get(),"global"),"sampling"),"max_context_window",
                            Weights::max_context,1,Weights::max_context);
        int context=min(weights.context,integer(state.settings(base_id),"max_context_window",global,1,Weights::max_context));
        if(ids.empty() || ids.size()+opts.limit>size_t(context))
            throw invalid_argument("Expected 1 to "+to_string(context)+" total tokens");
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
        activity.current=Activity::Active{model_id,id,ids.size()};

        string kind=chat?(stream?"chat.completion.chunk":"chat.completion"):"text_completion";
        string head="{\"id\":"+json_quote(id)+",\"object\":"+json_quote(kind)+",\"created\":"+
            to_string(time(nullptr))+",\"model\":"+json_quote(model_id)+",\"choices\":[";
        auto choice=[&](string content,string finish){
            string item=chat?(stream?"\"delta\":" : "\"message\":")+content:"\"text\":"+content;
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
        mx::reset_peak_memory();
        Resources before;
        auto before_ane=engine.usage();
        auto stats=generate(weights,ids,opts,[&](int token){
            activity.current->generated++;
            if(return_ids) token_list+=(token_list.empty()?"":",")+to_string(token);
            text.pending+=tokenizer.tokens.at(token);

            return text.flush();
        },media.spans.empty()?nullptr:&media,client.cache_read&&server_options.cache&&flag(req,"cache_prompt",true)?&engine.prefix:nullptr,engine.projection.get());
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
            ",\"cached_tokens\":"+to_string(stats.cached)+
            ",\"ple_hot_rows\":"+to_string(stats.hot_hits)+",\"ple_prefetches\":"+to_string(stats.overlaps)+
            ",\"graph_captures\":"+to_string(stats.captures)+",\"graph_replays\":"+to_string(stats.replays)+
            ",\"qsa_radix_rows\":"+to_string(stats.radix_rows)+
            ",\"lookup_drafted\":"+to_string(stats.lookup_drafted)+",\"lookup_accepted\":"+to_string(stats.lookup_accepted)+
            ",\"fused_moe_layers\":"+to_string(stats.fused)+
            ",\"decode_tps\":"+to_string(rate)+","+stats.timing_fields()+",\"mlx_peak_bytes\":"+to_string(mx::get_peak_memory())+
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
