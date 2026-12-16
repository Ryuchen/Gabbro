#pragma once
#include "activity.h"

struct ContextBench {
    struct Run:Activity::Run {
        int target=0;
        double fraction=0;
        string phase="prepare",message;
        string fields() const {
            return "\"phase\":"+json_quote(phase)+",\"message\":"+json_quote(message)+",\"progress\":"+to_string(fraction);
        }
        void progress(string step,double value,string text){
            phase=step;fraction=value;message=text;
            publish("{\"type\":\"progress\","+fields()+"}");
        }
    };
    deque<Run> runs;
    bool route(Http& c,Activity& a,Registry& models,Sampling options){
        string base="/admin/api/bench/context/";
        if(!c.path.starts_with(base)) return false;
        if(c.path==base+"active" && c.method=="GET"){
            if(runs.empty() || runs.back().status!="running")
                c.respond(R"({"running":false,"bench_id":null,"model_id":null})");
            else{
                auto& r=runs.back();
                c.respond("{\"running\":true,\"bench_id\":"+json_quote(r.id)+",\"model_id\":"+json_quote(r.model)+
                    ",\"target_tokens\":"+to_string(r.target)+"}");
            }
            return true;
        }
        if(c.path==base+"start" && c.method=="POST"){
            if(a.current || a.queued_plan){c.error("Engine busy","409 Conflict");return true;}
            auto req=c.parse();
            auto id=text_field(req.get(),"model_id");
            int target=integer(req.get(),"target_tokens",131072,16384,524288);
            if(!models.paths.contains(id) || (target&(target-1))) throw invalid_argument("Invalid context benchmark request");
            if(runs.size()>=16) runs.pop_front();
            auto& r=runs.emplace_back();
            r.target=target;r.id=uid();r.model=id;
            c.respond("{\"status\":\"started\",\"bench_id\":"+json_quote(r.id)+",\"target_tokens\":"+to_string(target)+"}");
            shutdown(c.fd,SHUT_WR);
            a.current=Activity::Active{id,r.id};
            try{measure(r,a,models,options);}
            catch(const Cancelled&){r.status="cancelled";r.error="Context benchmark cancelled";}
            catch(const exception& e){r.status="error";r.error=e.what();}
            if(!r.error.empty()) r.publish("{\"type\":\"error\",\"message\":"+json_quote(r.error)+"}");
            r.streams.clear();
            return true;
        }
        for(auto& r:runs){
            auto path=base+r.id+"/";
            if(c.path==path+"stream" && c.method=="GET") r.subscribe(a.incoming);
            else if(c.path==path+"results" && c.method=="GET")
                c.respond("{\"bench_id\":"+json_quote(r.id)+",\"status\":"+json_quote(r.status)+","+r.fields()+
                    ",\"result\":"+(r.results.empty()?"null":r.results.back())+
                    ",\"error\":"+(r.error.empty()?"null":json_quote(r.error))+"}");
            else if(c.path==path+"cancel" && c.method=="POST" && r.status=="running"){
                a.current->cancelled=true;
                c.respond("{\"status\":\"cancelled\",\"bench_id\":"+json_quote(r.id)+"}");
            }else continue;
            return true;
        }
        c.error("Unknown context benchmark","404 Not Found");return true;
    }
    static void measure(Run& r,Activity& a,Registry& models,Sampling options){
        auto start=Clock::now();
        r.progress("prepare",.02,"Loading "+r.model);
        auto& engine=models.load(r.model);
        auto& w=engine.weights;
        int cap=w.context;
        engine.prefix=Prefix{};
        gbr::clear_cache();
        auto memory=MemoryBudget::current();
        auto budget=memory.limit;
        if(!budget) throw runtime_error("Metal memory limit unavailable");
        // Ten attention layers and an optional draft, with one index per four rows.
        auto bytes=(10ULL+(options.depth>0))*(2*2*256+128/4)*sizeof(uint16_t);
        auto free=memory.remaining();
        int candidate=min(cap,r.target)/2048*2048;
        while(candidate>0 && candidate*bytes>free/2) candidate-=2048;
        if(!candidate) throw runtime_error("Insufficient Metal memory for a guarded context probe");
        vector<int> unit;
        engine.tokenizer.encode("The local context verification prompt includes data for attention and cache testing.\n",unit);
        if(unit.empty()) throw runtime_error("Empty context probe");
        vector<int> prompt(candidate-1);
        for(size_t i=0;i<prompt.size();i++) prompt[i]=unit[i%unit.size()];
        options.limit=1;
        a.current->prompt=prompt.size();
        int processed=0;
        r.progress("verify",.1,"PP"+to_string(prompt.size()));
        options.poll=[&]{
            a.pump();
            if(gbr::get_active_memory()>=budget) throw runtime_error("Context verification reached the memory limit");
            processed=min(int(prompt.size()),processed+options.chunk);
            r.progress("verify",.1+.85*processed/prompt.size(),"PP"+to_string(processed));
        };
        auto stats=generate(w,prompt,options,[](int){return true;},nullptr,nullptr,engine.projection.get());
        a.pump();
        if(stats.generated!=1 || stats.ttft<=0) throw runtime_error("Context verification failed");
        auto next=copy_json(a.state.data.get());
        set_json(object_at(get(next.get(),"models"),r.model),"max_context_window",to_string(candidate));
        a.state.commit(std::move(next));
        string count=to_string(candidate);
        string cap_reason=candidate<min(cap,r.target)/2048*2048?"memory":r.target<=cap?"target":"native";
        r.results.push_back("{\"model_id\":"+json_quote(r.model)+",\"target_tokens\":"+to_string(r.target)+
            ",\"native_context_length\":"+to_string(cap)+",\"measured_tokens\":"+count+",\"verified_tokens\":"+count+
            ",\"verified_prompt_tokens\":"+to_string(prompt.size())+",\"applied_tokens\":"+count+
            ",\"applied\":true,\"capped_by\":"+json_quote(cap_reason)+",\"attempts\":1,\"extended\":false,"
            "\"prefill_tps\":"+to_string(prompt.size()/stats.ttft)+",\"duration_s\":"+to_string(seconds(start))+
            ",\"prefill_priority\":\"context\"}");
        r.progress("apply",1,"Applied "+count);
        r.status="completed";
        r.publish("{\"type\":\"result\",\"data\":"+r.results.back()+"}");
        r.publish(R"({"type":"done","status":"completed"})");
    }
};
