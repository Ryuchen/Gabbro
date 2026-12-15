#pragma once
#include "activity.h"
#include "datasets.h"

struct Accuracy {
    struct Task {
        string id=uid(),model,profile;
        bool thinking;
        int limit;
        vector<pair<string,int>> exams;
    };
    fs::path data;
    deque<Task> waiting;
    deque<Activity::Run> runs;
    deque<string> results;
    string progress;
    bool running() const {return !runs.empty() && runs.back().status=="running";}
    string status(bool include) const {
        string queue,items;
        for(auto& task:waiting){
            string names;
            for(auto& [key,count]:task.exams) names+=(names.empty()?"":",")+json_quote(key);
            queue+=(queue.empty()?"{":",{")+string("\"model_id\":")+json_quote(task.model)+
                ",\"external\":false,\"benchmarks\":["+names+"]}";
        }
        if(include) for(auto& row:results) items+=(items.empty()?"":",")+row;
        bool live=running();
        return string("{\"running\":")+(live?"true":"false")+",\"current_model\":"+(live?json_quote(runs.back().model):"null")+
            ",\"current_bench_id\":"+(live?json_quote(runs.back().id):"null")+
            ",\"last_progress\":"+(live && !progress.empty()?progress:"null")+
            ",\"phase\":"+(live?"\"eval\"":"null")+",\"queue\":["+queue+"],\"results\":["+items+"]}";
    }
    static Task parse(Http& c,Registry& models){
        auto doc=c.parse();J req=doc.get(),exams=get(req,"benchmarks");
        Task task;
        task.model=text_field(req,"model_id");
        if(!models.paths.contains(task.model) || !json_object_is_type(exams,json_type_object))
            throw invalid_argument("Expected a registered model and benchmarks");
        if(get(req,"external")) throw invalid_argument("Only local evaluations are available");
        if(integer(req,"batch_size",1,1,128)!=1) throw invalid_argument("Set evaluation batch size to 1");
        task.thinking=flag(req,"enable_thinking");
        task.profile=text_field(req,"sampling_profile","deterministic");
        if(task.profile!="deterministic" && task.profile!="model_settings") throw invalid_argument("Invalid sampling profile");
        task.limit=integer(req,"max_tokens_override",0,1,8192);
        json_object_object_foreach(exams,key,value){
            if(!value || !Exam::files.contains(key)) throw invalid_argument(string("Unsupported evaluation: ")+key);
            task.exams.emplace_back(key,integer(exams,key,0,0,1000000));
        }
        if(task.exams.empty()) throw invalid_argument("Select at least one test");
        return task;
    }
    bool route(Http& c,Activity& a,Registry& models,Sampling options){
        string base="/admin/api/bench/accuracy/";
        if(!c.path.starts_with(base)) return false;
        string op=c.path.substr(base.size());
        if(c.method=="GET" && (op=="queue/status" || op=="results")){
            c.respond(status(op=="results"));
        }else if(c.method=="POST" && op=="results/reset"){
            results.clear();
            c.respond(R"({"status":"reset"})");
        }else if(c.method=="POST" && op=="cancel"){
            waiting.clear();
            if(running()) a.current->cancelled=true;
            c.respond(R"({"status":"cancelled"})");
        }else if(c.method=="DELETE" && op.starts_with("queue/")){
            size_t idx;
            auto last=op.data()+op.size();
            auto parsed=from_chars(op.data()+6,last,idx);
            if(parsed.ec!=errc{} || parsed.ptr!=last || idx>=waiting.size()){
                c.error("Unknown queue index","404 Not Found");return true;
            }
            waiting.erase(waiting.begin()+idx);
            c.respond(status(false));
        }else if(c.method=="GET" && op.ends_with("/stream")){
            for(auto& run:runs) if(op==run.id+"/stream"){run.subscribe(a.incoming);return true;}
            c.error("Unknown evaluation","404 Not Found");
        }else if(c.method=="POST" && op=="queue/add"){
            if((a.current && !running()) || waiting.size()>=16){
                c.error("Benchmark busy","409 Conflict");return true;
            }
            auto plan=parse(c,models);
            if(running()){
                waiting.push_back(std::move(plan));c.respond(status(false));return true;
            }
            bool first=true;
            for(;;){
                if(runs.size()>=8) runs.pop_front();
                auto& run=runs.emplace_back();
                run.id=plan.id;run.model=plan.model;progress.clear();
                a.current=Activity::Active{plan.model,plan.id};
                try{
                    if(first){c.respond(status(false));shutdown(c.fd,SHUT_WR);first=false;}
                    auto& engine=models.load(plan.model);
                    for(size_t i=0;i<plan.exams.size();i++) evaluate(engine,plan,i,a,options);
                    run.status="completed";
                    run.publish(R"({"type":"done","status":"completed"})");
                }catch(const Cancelled&){
                    run.status="cancelled";
                    run.publish(R"({"type":"done","status":"cancelled"})");
                }catch(const exception& e){
                    run.status="error";run.publish("{\"type\":\"error\",\"message\":"+json_quote(e.what())+"}");
                }
                run.streams.clear();
                if(waiting.empty()) break;
                plan=std::move(waiting.front());waiting.pop_front();
            }
        }else c.error("Unknown evaluation operation","404 Not Found");
        return true;
    }
    void evaluate(Engine& engine,const Task& task,size_t index,Activity& a,Sampling options){
        auto& [name,count]=task.exams[index];
        auto& run=runs.back();
        auto start=Clock::now();
        Exam exam(data,name,count);
        options.limit=max(task.limit,task.thinking?8192:name=="gsm8k"?512:name=="mmlu_pro"?2048:128);
        options.poll=[&]{a.pump();};
        if(task.profile=="model_settings"){
            auto s=a.state.settings(task.model);
            options.temperature=real_option(s,"temperature",0,0,2);
            options.top_p=real_option(s,"top_p",1,1e-10,1);
            options.top_k=integer(s,"top_k",0,0,248320);
            options.min_p=real_option(s,"min_p",0,0,1);
            options.repetition=real_option(s,"repetition_penalty",1,.01,100);
            options.presence=real_option(s,"presence_penalty",0,-2,2);
            options.frequency=real_option(s,"frequency_penalty",0,-2,2);
        }
        auto total=exam.selection.size();
        string info="\"model_id\":"+json_quote(task.model)+",\"benchmark\":"+json_quote(name);
        string questions;
        map<string,pair<int,int>> categories;
        int correct=0,truncated=0,truncated_correct=0;
        for(size_t i=0;i<total;i++){
            a.pump();
            progress="{\"type\":\"progress\",\"phase\":\"eval\","+info+",\"current\":"+to_string(index)+
                ",\"total\":"+to_string(task.exams.size())+",\"bench_current\":"+to_string(i)+
                ",\"bench_total\":"+to_string(total)+",\"message\":"+json_quote(name+" "+to_string(i+1)+"/"+to_string(total))+"}";
            if(!run.events.empty() && run.events.back().starts_with("{\"type\":\"progress\"")) run.events.pop_back();
            run.publish(progress);
            auto idx=exam.selection[i];
            auto q=exam.question(exam.rows[idx].get(),idx);
            auto messages=own(json_object_new_array());
            add_json(messages.get(),"{\"role\":\"user\",\"content\":"+json_quote(q.prompt)+"}");
            auto prompt=engine.tokenizer.chat(messages.get(),task.thinking);
            if(prompt.empty() || prompt.size()+options.limit>16384) throw runtime_error("Evaluation exceeds native context limit");
            a.current->prompt=prompt.size();a.current->generated=0;
            Text answer;
            answer.emit=[](const string&){};
            auto stats=generate(engine.weights,prompt,options,[&](int token){
                a.current->generated++;
                answer.pending+=engine.tokenizer.tokens.at(token);
                return answer.flush();
            },nullptr,nullptr,engine.projection.get());
            answer.flush(true);
            auto predicted=q.extract(answer.output);
            bool match=predicted==q.expected;
            correct+=match;truncated+=!stats.stopped;truncated_correct+=match && !stats.stopped;
            if(!q.category.empty()){
                auto& [hits,seen]=categories[q.category];
                hits+=match;seen++;
            }
            questions+=(questions.empty()?"{":",{")+string("\"id\":")+json_quote(q.id)+",\"correct\":"+(match?"true":"false")+
                ",\"expected\":"+json_quote(q.expected)+",\"predicted\":"+json_quote(predicted)+",\"question\":"+json_quote(q.prompt)+
                ",\"raw_response\":"+json_quote(answer.output)+",\"category\":"+json_quote(q.category)+
                ",\"time_s\":"+to_string(stats.total)+",\"finish_reason\":"+(stats.stopped?"\"stop\"":"\"length\"")+
                ",\"prompt_tokens\":"+to_string(prompt.size())+",\"completion_tokens\":"+to_string(stats.generated)+"}";
        }
        auto scores=own(json_object_new_object());
        for(auto& [cat,values]:categories) set_json(scores.get(),cat.c_str(),to_string(double(values.first)/values.second));
        size_t finished=total-truncated;
        string result="{"+info+",\"accuracy\":"+to_string(double(correct)/total)+",\"external\":false,\"thinking_used\":"+
            (task.thinking?"true":"false")+",\"total\":"+to_string(total)+",\"correct\":"+to_string(correct)+
            ",\"dataset_total\":"+to_string(exam.rows.size())+",\"time_s\":"+to_string(seconds(start))+
            ",\"sampling_profile\":"+json_quote(task.profile)+",\"max_tokens\":"+to_string(options.limit)+
            ",\"category_scores\":"+dump(scores.get())+",\"truncated_count\":"+to_string(truncated)+
            ",\"truncated_correct_count\":"+to_string(truncated_correct)+",\"finished_count\":"+to_string(finished)+
            ",\"finished_accuracy\":"+(finished?to_string(double(correct-truncated_correct)/finished):"null")+
            ",\"question_results\":["+questions+"]}";
        if(results.size()>=64) results.pop_front();
        results.push_back(result);
        run.publish("{\"type\":\"result\",\"data\":"+result+"}");
    }
};
