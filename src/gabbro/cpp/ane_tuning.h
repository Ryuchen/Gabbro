#pragma once
#include "activity.h"

// Compare placement of the native MTP projection. Never apply a result automatically.
struct AneTuning {
    struct Result {
        int count=0,tokens=0;
        double ttft=0,total=0;
        size_t peak=0;
        uint64_t energy=0;
        bool valid_energy=true,consistent=true;
        AneUsage usage;
        string json(string mode,int length) const {
            auto decode=total-ttft;
            return "{\"mode\":"+json_quote(mode)+",\"repeats\":"+to_string(count)+
                ",\"consistent\":"+(consistent?"true":"false")+",\"pp_tps\":"+to_string(length*count/ttft)+
                ",\"tg_tps\":"+to_string(decode>0?(tokens-count)/decode:0)+",\"latency_ms\":"+to_string(1000*total/count)+
                ",\"peak_memory_bytes\":"+to_string(peak)+",\"process_energy_nj\":"+(valid_energy?to_string(energy/count):"null")+
                ","+usage.fields({})+"}";
        }
    };
    struct Run {
        string id,model,status="running",error,best;
        int length,repeats,done=0;
        array<Result,3> rows{};
        string json() const {
            string results;
            for(int i=0;i<3;i++) if(rows[i].count)
                results+=(results.empty()?"":",")+rows[i].json(modes[i],length);
            return "{\"tuning_id\":"+json_quote(id)+",\"model_id\":"+json_quote(model)+",\"status\":"+json_quote(status)+
                ",\"backend\":\"native_mtp\",\"total\":"+to_string(3*repeats)+",\"completed\":"+to_string(done)+
                ",\"sequence_length\":"+to_string(length)+",\"results\":["+results+"],\"recommended_mode\":"+
                (best.empty()?"null":json_quote(best))+",\"error\":"+(error.empty()?"null":json_quote(error))+"}";
        }
    };
    static constexpr const char* modes[]={"off","prompt","on"};
    deque<Run> runs;
    bool route(Http& c,Activity& a,Registry& models,Sampling options){
        string base="/admin/api/bench/ane-tune/";
        if(!c.path.starts_with(base)) return false;
        if(c.path==base+"start" && c.method=="POST"){
            if(a.current || a.queued_plan){c.error("Engine busy","409 Conflict");return true;}
            auto body=c.parse();
            auto id=text_field(body.get(),"model_id");
            auto backend=text_field(body.get(),"backend","qwen");
            int length=integer(body.get(),"sequence_length",1024,1024,8192);
            int repeats=integer(body.get(),"repeats",2,1,5);
            if(length%64 || (backend!="qwen" && backend!="native_mtp"))
                throw invalid_argument("Expected a Qwen MTP sequence length divisible by 64");
            if(!models.current || models.active!=id || !models.current->weights.qwen4() || options.depth<1)
                throw invalid_argument("Load a native Qwen4 MTP model and enable MTP before tuning");
            if(runs.size()>=16) runs.pop_front();
            auto& r=runs.emplace_back();
            r.id=uid();r.model=id;r.length=length;r.repeats=repeats;
            c.respond(r.json());
            shutdown(c.fd,SHUT_WR);
            a.current=Activity::Active{id,r.id};
            try{measure(r,a,*models.current,options);}
            catch(const Cancelled&){r.status="cancelled";}
            catch(const exception& ex){r.status="error";r.error=ex.what();}
            return true;
        }
        for(auto& r:runs){
            auto path=base+r.id+"/";
            if(c.path==path+"results" && c.method=="GET") c.respond(r.json());
            else if(c.path==path+"cancel" && c.method=="POST"){
                if(r.status=="running" && a.current && a.current->id==r.id) a.current->cancelled=true;
                c.respond(r.json());
            }else continue;
            return true;
        }
        c.error("Unknown tuning run","404 Not Found");return true;
    }
    static void measure(Run& r,Activity& a,Engine& engine,Sampling options){
        vector<int> unit;
        engine.tokenizer.encode("List the integers in ascending order, starting at one.\n1, 2, 3, 4, 5, ",unit);
        if(unit.empty()) throw runtime_error("Empty calibration prompt");
        vector<int> prompt(r.length);
        for(int i=0;i<r.length;i++) prompt[i]=unit[i%unit.size()];
        options.limit=32;
        options.poll=[&]{a.pump();};
        a.current->prompt=r.length;
        // A shallow copy shares compiled programs but isolates usage counters and mode.
        auto projection=engine.projection?*engine.projection:DraftProjection(engine.weights,AneMode::prompt);
        projection.usage={};
        vector<int> reference;
        auto sample=[&](int mode,bool warm){
            a.pump();
            a.current->generated=0;
            projection.prompt_only=mode==1;
            projection.usage={};
            vector<int> tokens;
            mx::reset_peak_memory();
            Resources before;
            auto stats=generate(engine.weights,prompt,options,[&](int token){
                tokens.push_back(token);a.current->generated++;return true;
            },nullptr,nullptr,mode?&projection:nullptr);
            Resources after;
            if(warm) return;
            if(stats.ttft<=0 || stats.generated<2 || (mode && !projection.usage.calls))
                throw runtime_error("Insufficient calibration data");
            if(!r.done) reference=tokens;
            auto& row=r.rows[mode];
            row.consistent &= reference==tokens;
            row.count++;row.ttft+=stats.ttft;row.total+=stats.total;row.tokens+=stats.generated;
            row.peak=max(row.peak,mx::get_peak_memory());
            if(before.available && after.available && after.r.ri_energy_nj>=before.r.ri_energy_nj)
                row.energy+=after.r.ri_energy_nj-before.r.ri_energy_nj;
            else row.valid_energy=false;
            row.usage.calls+=projection.usage.calls;row.usage.prompt+=projection.usage.prompt;
            row.usage.decode+=projection.usage.decode;row.usage.elapsed+=projection.usage.elapsed;
            r.done++;
        };
        for(int i=0;i<3;i++) sample(i,true);
        for(int pass=0;pass<r.repeats;pass++)
            for(int i=0;i<3;i++) sample(pass%2?2-i:i,false);
        a.pump();
        double quickest=INFINITY;
        if(r.rows[0].consistent) for(int i=0;i<3;i++){
            auto& row=r.rows[i];
            if(row.consistent && row.total<quickest){quickest=row.total;r.best=modes[i];}
        }
        r.status="completed";
    }
};
