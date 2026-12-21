#pragma once
#include "queue.h"
#include "settings.h"

struct Activity {
    struct Active {
        string model,id;
        size_t prompt=0,generated=0;
        Clock::time_point started=Clock::now();
        bool cancelled=false;
    };
    struct Run {
        string id,model,profile,status="running",error;
        vector<string> results,events;
        vector<shared_ptr<Http>> streams;
        void publish(string event){
            events.push_back(event);
            erase_if(streams,[&](auto& client){
                try{client->event(event);return false;}
                catch(const Disconnected&){return true;}
            });
        }
        void subscribe(shared_ptr<Http> client){
            if(streams.size()>=4) throw invalid_argument("Too many benchmark subscribers");
            client->stream();
            for(auto& event:events) client->event(event);
            if(status=="running") streams.push_back(std::move(client));
        }
        void finish(string state,string detail=""){
            status=state;error=detail;
            publish("{\"type\":\"done\",\"status\":"+json_quote(state)+",\"error\":"+json_quote(detail)+"}");
            if(state=="failed") publish("{\"type\":\"error\",\"message\":"+json_quote(detail)+"}");
            else publish(R"({"type":"upload_skipped","reason":"native"})");
            streams.clear();
        }
    };
    struct Plan {
        string id=uid(),model,profile;
        vector<int> sizes;
        fs::path path;
        int limit;
        bool warmup;
    };
    deque<Plan> waiting;
    string queue_json() const {
        string rows;
        for(auto& task:waiting)
            rows+=(rows.empty()?"{":",{")+string("\"queue_id\":")+json_quote(task.id)+
                ",\"model_id\":"+json_quote(task.model)+",\"external\":false}";
        return "["+rows+"]";
    }
    function<Plan(Http&)> queued_plan;
    Inbox inbox;
    function<bool(Http&)> job_control;
    deque<Run> runs;
    optional<Active> current;
    Stats decode;
    shared_ptr<Http> incoming;
    NativeState& state;
    const fs::path corpora;
    Activity(NativeState& state,fs::path corpora):state(state),corpora(std::move(corpora)){}
    string summary(){
        string items;
        if(current){
            auto& a=*current;
            items="{\"id\":"+json_quote(a.model)+",\"model_id\":"+json_quote(a.model)+",\"active_requests\":1,\"running_requests\":[{\"request_id\":"+
                json_quote(a.id)+",\"prompt_tokens\":"+to_string(a.prompt)+",\"generated_tokens\":"+to_string(a.generated)+
                ",\"elapsed_seconds\":"+to_string(seconds(a.started))+"}]}";
        }
        return "{\"models\":["+items+"],\"total_active_requests\":"+to_string(current?1:0)+
               ",\"total_waiting_requests\":"+to_string(inbox.waiting())+"}";
    }
    bool route(Http& c){
        if(!Inbox::priority(c)) return false;
        if(job_control && job_control(c)) return true;
        if(c.path=="/admin/api/activity" && c.method=="GET"){
            c.respond("{\"active_models\":"+summary()+",\"decode\":{"+decode.timing_fields()+"}}");return true;
        }
        if(c.method=="POST" && c.path.ends_with("/abort")){
            if(!current || c.path!="/admin/api/models/"+current->model+"/requests/"+current->id+"/abort"){
                c.error("No such active request","404 Not Found");return true;
            }
            current->cancelled=true;
            c.respond("{\"status\":\"ok\",\"model_id\":"+json_quote(current->model)+",\"request_id\":"+json_quote(current->id)+"}");
            return true;
        }
        if(c.path=="/admin/api/bench/start" && c.method=="POST"){
            if(!queued_plan || waiting.size()>=16){
                c.error("Benchmark busy","409 Conflict");return true;
            }
            waiting.push_back(queued_plan(c));
            c.respond("{\"status\":\"queued\",\"queue_id\":"+json_quote(waiting.back().id)+
                      ",\"queue\":"+queue_json()+"}");
            return true;
        }
        if(c.path.starts_with("/admin/api/bench/queue/") && c.method=="DELETE"){
            if(!erase_if(waiting,[&](auto& p){return c.path=="/admin/api/bench/queue/"+p.id;}))
                c.error("Queue entry not found","404 Not Found");
            else c.respond("{\"queue\":"+queue_json()+"}");
            return true;
        }
        if(c.path=="/admin/api/bench/active"){
            if(runs.empty() || runs.back().status!="running")
                c.respond(R"({"running":false,"bench_id":null,"model_id":null,"context_profile":null,"queue":[]})");
            else{
                auto& run=runs.back();
                c.respond("{\"running\":true,\"bench_id\":"+json_quote(run.id)+",\"model_id\":"+json_quote(run.model)+
                          ",\"context_profile\":"+json_quote(run.profile)+",\"queue_id\":"+json_quote(run.id)+",\"queue\":"+queue_json()+"}");
            }
            return true;
        }
        for(auto& run:runs){
            string base="/admin/api/bench/"+run.id+"/";
            if(!c.path.starts_with(base)) continue;
            string op=c.path.substr(base.size());
            if(op=="results" && c.method=="GET"){
                string rows;
                for(auto& entry:run.results) rows+=(rows.empty()?"":",")+entry;
                c.respond("{\"bench_id\":"+json_quote(run.id)+",\"status\":"+json_quote(run.status)+
                          ",\"context_profile\":"+json_quote(run.profile)+",\"results\":["+rows+"],\"error\":"+
                          (run.error.empty()?"null":json_quote(run.error))+"}");
            }else if(op=="cancel" && c.method=="POST" && run.status=="running" && current){
                waiting.clear();
                current->cancelled=true;
                c.respond("{\"status\":\"cancelled\",\"bench_id\":"+json_quote(run.id)+"}");
            }else if(op=="stream" && c.method=="GET"){
                run.subscribe(incoming);
            }else throw invalid_argument("Invalid benchmark operation");
            return true;
        }
        c.error("Unknown operation","404 Not Found");return true;
    }

    void pump(){
        // All Metal state and administration stay on the owner thread.
        for(int i=0;i<8;i++){
            auto client=inbox.next(true);
            if(!client) break;
            incoming=client;
            try{
                try{if(!state.auth(*client)) route(*client);}
                catch(const exception& ex){client->error(ex.what(),"400 Bad Request");}
            }catch(const Disconnected&){}
            incoming.reset();
        }
        if(current && current->cancelled) throw Cancelled{};
    }
    Plan plan(Http& c,const Registry& models){
        auto doc=c.parse();J req=doc.get();
        auto model=text_field(req,"model_id");
        auto profile=text_field(req,"context_profile","code_python");
        auto lengths=get(req,"prompt_lengths");
        if(!models.paths.contains(model) || !length(lengths) || length(lengths)>16)
            throw invalid_argument("Expected registered model and 1 to 16 prompt lengths");
        if(auto batch=get(req,"batch_sizes");batch && length(batch))
            throw invalid_argument("Only single-request benchmark supported");
        if(!component(profile)) throw invalid_argument("Invalid corpus");
        auto path=corpora/(profile+".txt");
        ifstream file(path);
        if(!file) throw invalid_argument("Benchmark corpus unavailable: "+profile);
        if(get(req,"external") || flag(req,"align_prompt_to_ane") || flag(req,"force_lm_engine"))
            throw invalid_argument("Unsupported benchmark option");
        int limit=integer(req,"generation_length",128,1,8192);
        int context=models.context_limit(model);
        vector<int> sizes;
        for(size_t i=0;i<length(lengths);i++){
            auto size=json_object_get_int(element(lengths,i));
            if(size<1 || size>context-limit) throw invalid_argument("Invalid prompt length");
            sizes.push_back(size);
        }
        sort(sizes.begin(),sizes.end());
        auto warm=text_field(req,"warmup_mode","quick");
        if(warm!="quick" && warm!="none") throw invalid_argument("Unsupported warmup mode");
        return Plan{uid(),model,profile,std::move(sizes),path,limit,warm=="quick"};
    }
    void benchmark(Http& c,Registry& models,Sampling options){
        auto first=plan(c,models);
        c.respond("{\"status\":\"started\",\"bench_id\":"+json_quote(first.id)+",\"total_tests\":"+to_string(first.sizes.size())+"}");
        shutdown(c.fd,SHUT_WR);
        waiting.push_back(std::move(first));
        queued_plan=[this,&models](Http& request){return plan(request,models);};
        while(!waiting.empty()){
            auto task=std::move(waiting.front());
            waiting.pop_front();
            execute(task,models,options);
        }
        queued_plan=nullptr;
    }
    void execute(const Plan& task,Registry& models,Sampling options){
        if(runs.size()>=16) runs.pop_front();
        auto& run=runs.emplace_back();
        run.model=task.model;run.profile=task.profile;run.id=task.id;
        current=Active{task.model,run.id};
        try{
            auto& sizes=task.sizes;
            auto& model=task.model;
            ifstream file(task.path);
            options.limit=task.limit;
            auto& engine=models.load(model);
            engine.prepare_draft(options);
            vector<int> tokens;
            string line;
            int maximum=*max_element(sizes.begin(),sizes.end());
            while(int(tokens.size())<maximum && getline(file,line)) engine.tokenizer.encode(line+"\n",tokens);
            if(int(tokens.size())<maximum) throw runtime_error("Not enough corpus tokens");
            options.poll=[&]{pump();};
            auto decode=[&](int size,Sampling opts){
                current->generated=0;current->prompt=size;
                return generate(engine.weights,{tokens.begin(),tokens.begin()+size},opts,
                    [&](int){current->generated++;return true;},nullptr,nullptr,engine.projection.get());
            };
            if(task.warmup){
                auto warm=options;warm.limit=4;
                decode(min(options.chunk,maximum),warm);
            }
            for(int size:sizes){
                pump();
                run.publish("{\"type\":\"progress\",\"phase\":\"single\",\"message\":\"PP"+to_string(size)+
                    "\",\"current\":"+to_string(run.results.size()+1)+",\"total\":"+to_string(sizes.size())+
                    ",\"prompt_length\":"+to_string(size)+"}");
                gbr::reset_peak_memory();
                auto before=engine.usage();
                Resources start;
                auto result=decode(size,options);
                Resources end;
                auto elapsed=result.total-result.ttft;
                auto rate=elapsed>0?(result.generated-1)/elapsed:0.;
                auto energy=start.available && end.available && end.r.ri_energy_nj>=start.r.ri_energy_nj?
                    to_string(end.r.ri_energy_nj-start.r.ri_energy_nj):"null";
                auto row="{\"prompt_length\":"+to_string(size)+",\"prompt_tokens\":"+to_string(size)+
                    ",\"generation_tokens\":"+to_string(result.generated)+",\"ttft_ms\":"+to_string(result.ttft*1000)+
                    ",\"test_type\":\"single\",\"pp\":"+to_string(size)+",\"tg\":"+to_string(result.generated)+
                    ",\"tpot_ms\":"+to_string(rate>0?1000/rate:0)+",\"e2e_latency_s\":"+to_string(result.total)+
                    ",\"total_throughput\":"+to_string((size+result.generated)/result.total)+
                    ",\"peak_memory_bytes\":"+to_string(gbr::get_peak_memory())+
                    ",\"processing_tps\":"+to_string(size/result.ttft)+",\"gen_tps\":"+to_string(rate)+
                    ",\"pp_tps\":"+to_string(size/result.ttft)+",\"tg_tps\":"+to_string(rate)+
                    ",\"peak_memory_gb\":"+to_string(gbr::get_peak_memory()/1073741824.)+
                    ",\"process_energy_nj\":"+energy+",\"cpu_ns\":"+to_string(end.cpu_ns-start.cpu_ns)+
                    end.disk_fields(start)+",\"chunk\":"+to_string(options.chunk)+","+
                    result.timing_fields()+","+engine.usage().fields(before)+"}";
                run.results.push_back(row);
                run.publish("{\"type\":\"result\",\"data\":"+row+"}");
            }
            run.finish("completed");
        }catch(const Cancelled&){run.finish("cancelled");}
        catch(const exception& ex){run.finish("failed",ex.what());}
    }
};
