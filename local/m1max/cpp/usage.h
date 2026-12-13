#pragma once
#include "settings.h"
#include <sqlite3.h>

struct History {
    using Row=array<double,10>;
    unique_ptr<sqlite3,decltype(&sqlite3_close)> database{nullptr,sqlite3_close};
    int dropped=0;
    bool enabled=true;
    explicit History(const fs::path& path){
        sqlite3* db=nullptr;
        auto code=sqlite3_open((path/"usage.sqlite3").c_str(),&db);
        database.reset(db);
        if(code!=SQLITE_OK || sqlite3_exec(db,
            "CREATE TABLE IF NOT EXISTS hourly (hour INTEGER, model TEXT, requests INTEGER, prompt INTEGER,"
            "completion INTEGER,cached INTEGER, prefill REAL,decode REAL,elapsed REAL,timed INTEGER,"
            "energy REAL,cpu REAL,PRIMARY KEY(hour,model));"
            "CREATE TABLE IF NOT EXISTS lifetime AS SELECT model,sum(requests) requests,sum(prompt) prompt,"
            "sum(completion) completion,sum(cached) cached,sum(prefill) prefill,sum(decode) decode "
            "FROM hourly GROUP BY model;"
            "CREATE UNIQUE INDEX IF NOT EXISTS lifetime_model ON lifetime(model)",nullptr,nullptr,nullptr)!=SQLITE_OK)
            database.reset();
    }
    auto prepare(const char* sql){
        sqlite3_stmt* stmt=nullptr;
        if(!database || sqlite3_prepare_v2(database.get(),sql,-1,&stmt,nullptr)!=SQLITE_OK)
            throw runtime_error("Usage history unavailable");
        return unique_ptr<sqlite3_stmt,decltype(&sqlite3_finalize)>(stmt,sqlite3_finalize);
    }
    map<string,Row> session;
    void count(const string& model,size_t prompt,const Stats& stats){
        auto& row=session[model];
        row[0]++;row[1]+=prompt;row[2]+=stats.generated;row[3]+=stats.cached;
        row[4]+=stats.ttft;row[5]+=stats.total-stats.ttft;
        try{
            auto stmt=prepare("INSERT INTO lifetime VALUES (?,1,?,?,?,?,?) ON CONFLICT(model) DO UPDATE SET "
                "requests=requests+1,prompt=prompt+excluded.prompt,completion=completion+excluded.completion,"
                "cached=cached+excluded.cached,prefill=prefill+excluded.prefill,decode=decode+excluded.decode");
            sqlite3_bind_text(stmt.get(),1,model.c_str(),-1,SQLITE_TRANSIENT);
            int i=2;
            for(double value:{double(prompt),double(stats.generated),double(stats.cached),stats.ttft,stats.total-stats.ttft})
                sqlite3_bind_double(stmt.get(),i++,value);
            if(sqlite3_step(stmt.get())!=SQLITE_DONE) throw runtime_error("Cannot update lifetime metrics");
        }catch(const exception& e){cerr<<e.what()<<endl;}
    }
    void clear_lifetime(){
        auto stmt=prepare("DELETE FROM lifetime");
        if(sqlite3_step(stmt.get())!=SQLITE_DONE) throw runtime_error("Cannot clear lifetime metrics");
    }
    Row totals(const string& model,bool all){
        Row result{};
        if(!all){
            for(auto& [key,row]:session) if(model.empty() || key==model)
                for(int i=0;i<6;i++) result[i]+=row[i];
        }else if(database){
            auto stmt=prepare("SELECT sum(requests),sum(prompt),sum(completion),sum(cached),sum(prefill),sum(decode) "
                              "FROM lifetime WHERE (?='' OR model=?)");
            for(int i:{1,2}) sqlite3_bind_text(stmt.get(),i,model.c_str(),-1,SQLITE_TRANSIENT);
            if(sqlite3_step(stmt.get())==SQLITE_ROW)
                for(int i=0;i<6;i++) result[i]=sqlite3_column_double(stmt.get(),i);
        }
        return result;
    }
    static string local(time_t value,const char* format){
        tm date{};
        localtime_r(&value,&date);
        char out[64];
        strftime(out,sizeof out,format,&date);
        return out;
    }
    void record(const string& model,size_t prompt,const Stats& stats,double energy,double cpu){
        if(!enabled) return;
        try{
            auto now=time(nullptr);
            tm date{};localtime_r(&now,&date);
            date.tm_min=date.tm_sec=0;
            auto stmt=prepare("INSERT INTO hourly VALUES (?,?,1,?,?,?,?,?,?,1,?,?) ON CONFLICT(hour,model) DO UPDATE SET "
                "requests=requests+1,prompt=prompt+excluded.prompt,completion=completion+excluded.completion,"
                "cached=cached+excluded.cached,prefill=prefill+excluded.prefill,decode=decode+excluded.decode,"
                "elapsed=elapsed+excluded.elapsed,timed=timed+1,energy=CASE WHEN energy<0 OR excluded.energy<0 THEN -1 ELSE energy+excluded.energy END,cpu=cpu+excluded.cpu");
            sqlite3_bind_int64(stmt.get(),1,mktime(&date));
            sqlite3_bind_text(stmt.get(),2,model.c_str(),-1,SQLITE_TRANSIENT);
            int k=3;
            for(double value:{double(prompt),double(stats.generated),double(stats.cached),stats.ttft,
                              stats.total-stats.ttft,stats.total,energy,cpu})
                sqlite3_bind_double(stmt.get(),k++,value);
            if(sqlite3_step(stmt.get())!=SQLITE_DONE) throw runtime_error("Cannot update usage history");
            auto prune=prepare("DELETE FROM hourly WHERE hour<?");
            sqlite3_bind_int64(prune.get(),1,now-400LL*86400);
            if(sqlite3_step(prune.get())!=SQLITE_DONE) cerr<<"History expiry failed\n";
        }catch(const exception& e){dropped++;cerr<<e.what()<<endl;}
    }
    static string fields(const Row& r){
        string out;
        int i=0;
        for(auto name:{"requests","prompt_tokens","completion_tokens","cached_tokens","prefill_seconds",
                       "generation_seconds","request_seconds","timed_requests","process_energy_j","cpu_seconds"}){
            if(i) out+=",";
            out+=json_quote(name)+":"+(i==8 && (!r[0] || r[8]<0)?"null":i<4 || i==7?to_string(int64_t(r[i])):to_string(r[i]));
            i++;
        }
        auto ratio=[](double a,double b){return b?to_string(a/b):"null";};
        return out+",\"total_tokens\":"+to_string(int64_t(r[1]+r[2]))+
            ",\"cache_efficiency\":"+(r[1]?ratio(r[3],r[1]):"0")+
            ",\"generation_tps\":"+ratio(max(0.,r[2]-r[0]),r[5])+",\"prefill_tps\":"+ratio(r[1]-r[3],r[4])+
            ",\"average_request_seconds\":"+ratio(r[6],r[7]);
    }
    void query(Http& c,const deque<string>& recent){
        string period=c.params.contains("range")?c.params.at("range"):"today";
        auto model=c.params["model"];
        bool detail=c.params["include_details"]=="true" || c.params["include_details"]=="1";
        tm date{};
        auto now=time(nullptr);
        localtime_r(&now,&date);
        date.tm_hour=date.tm_min=date.tm_sec=0;
        auto day=[&](int diff){
            auto d=date;d.tm_mday+=diff;d.tm_isdst=-1;return mktime(&d);
        };
        int offset=period=="today"?0:period=="yesterday"?-1:period=="month"?1-date.tm_mday:
            period=="7d"?-6:period=="30d"?-29:period=="90d"?-89:1;
        if(offset>0) throw invalid_argument("Invalid usage range");
        auto start=day(offset),end=day(period=="yesterday"?0:1);
        map<string,array<int64_t,24>> heat;
        map<string,Row> days,models;
        map<int64_t,Row> hours;
        Row totals{};
        for(int i=offset;day(i)<end;i++){
            string key=local(day(i),"%F");
            heat[key]={};days[key]={};
        }
        if(!database){c.error("Usage history unavailable","503 Service Unavailable");return;}
        auto stmt=prepare("SELECT * FROM hourly WHERE hour>=? AND hour<? AND (?='' OR model=?)");
        sqlite3_bind_int64(stmt.get(),1,start);sqlite3_bind_int64(stmt.get(),2,end);
        for(int i:{3,4}) sqlite3_bind_text(stmt.get(),i,model.c_str(),-1,SQLITE_TRANSIENT);
        while(enabled){
            auto result=sqlite3_step(stmt.get());
            if(result==SQLITE_DONE) break;
            if(result!=SQLITE_ROW){c.error("Usage history unavailable","503 Service Unavailable");return;}
            time_t timestamp=sqlite3_column_int64(stmt.get(),0);
            string id=reinterpret_cast<const char*>(sqlite3_column_text(stmt.get(),1));
            auto key=local(timestamp,"%F");
            auto hour=stoi(local(timestamp,"%H"));
            for(int i=0;i<10;i++){
                double value=sqlite3_column_double(stmt.get(),2+i);
                for(auto r:{&totals,&models[id],&days[key],&hours[timestamp]})
                    (*r)[i]=i==8 && (value<0 || (*r)[i]<0)?-1:(*r)[i]+value;
                if(i==1 || i==2) heat[key][hour]+=int64_t(value);
            }
        }
        string rows,chart,daily,hourly,entries;
        vector<pair<string,Row>> ordered(models.begin(),models.end());
        stable_sort(ordered.begin(),ordered.end(),[](auto& a,auto& b){
            return a.second[1]+a.second[2]>b.second[1]+b.second[2];
        });
        for(auto& [id,row]:ordered) rows+=(rows.empty()?"{":",{")+string("\"model_id\":")+json_quote(id)+","+fields(row)+"}";
        for(auto& [key,slots]:heat){
            string values;
            for(auto n:slots) values+=(values.empty()?"":",")+to_string(n);
            chart+=(chart.empty()?"{":",{")+string("\"date\":")+json_quote(key)+",\"tokens\":["+values+"]}";
            daily+=(daily.empty()?"{":",{")+string("\"date\":")+json_quote(key)+","+fields(days.at(key))+"}";
        }
        for(auto& [t,row]:hours) hourly+=(hourly.empty()?"{":",{")+string("\"timestamp_hour\":")+to_string(t)+","+fields(row)+"}";
        if(enabled) for(auto& entry:recent){
            auto data=own(json_tokener_parse(entry.c_str()));
            auto t=json_object_get_int64(get(data.get(),"created"));
            if(t>=start && t<end && (model.empty() || text_field(data.get(),"model")==model))
                entries+=(entries.empty()?"":",")+entry;
        }
        c.respond("{\"range\":"+json_quote(period)+",\"start\":"+json_quote(local(start,"%FT%T%z"))+
            ",\"end\":"+json_quote(local(end,"%FT%T%z"))+",\"timezone\":\"server local time\",\"retention_days\":400,"
            "\"flush_seconds\":0,\"available\":true,\"enabled\":"+(enabled?"true":"false")+
            ",\"dropped_requests\":"+to_string(dropped)+",\"totals\":{"+fields(totals)+"},\"models\":["+rows+
            "],\"heatmap\":["+chart+"],\"entries\":["+entries+"]"+
            (detail?",\"daily\":["+daily+"],\"hourly\":["+hourly+"]":"")+"}");
    }
};
