#pragma once
#include "activity.h"

struct Conversion {
    string id=uid(),name,source,target,output,status="pending",error;
    int level=4,group=64,progress=0;
    bool cancelled=false,requantize=false;
    mx::Dtype dtype=mx::bfloat16;
    uint64_t size=0,parameters=0,peak=0;

    static int bits_for(const string& p,int layers,int base){
        auto pos=p.find("layers.");
        int index=pos==string::npos?-1:atoi(p.c_str()+pos+7);
        bool sensitive=index>=0 && (index<layers/8 || index>=7*layers/8);
        if(p=="lm_head" || (sensitive && p.ends_with(".v_proj"))) return max(base,6);
        if(p.ends_with(".down_proj")) return max(base,sensitive?6:5);
        if(p.ends_with(".o_proj") || (sensitive && (p.ends_with(".q_proj") || p.ends_with(".k_proj"))))
            return max(base,5);
        return base;
    }
    void configure(Registry& models,Depot& depot,J request){
        auto path=str(get(request,"model_path"));
        for(auto& [key,dir]:models.paths) if(dir==path || key==path){name=key;source=dir;break;}
        if(name.empty() || !component(name)) throw invalid_argument("Expected registered model path");
        double requested=real_option(request,"oq_level",4,2,8);
        if(requested!=int(requested) || requested==7) throw invalid_argument("Supported levels are 2, 3, 4, 5, 6, 8");
        level=int(requested);
        group=integer(request,"group_size",64,32,128);
        if(group!=32 && group!=64 && group!=128) throw invalid_argument("Invalid group size");
        auto precision=text_field(request,"dtype","bfloat16");
        if(precision=="float16") dtype=mx::float16;
        else if(precision!="bfloat16") throw invalid_argument("Unsupported dtype");
        requantize=flag(request,"allow_requantize");
        for(auto field:{"enhanced","preserve_mtp","hadamard","preserve_ngram_table"})
            if(flag(request,field)) throw invalid_argument("Unsupported conversion option "+string(field));
        if(!text_field(request,"sensitivity_model_path").empty()) throw invalid_argument("External sensitivity unsupported");
        auto config=own(json_object_from_file((source+"/config.json").c_str()));
        auto type=text_field(config.get(),"model_type");
        if(type!="qwen2" && type!="qwen3") throw invalid_argument("Expected Qwen2 or Qwen3 dense source");
        if(get(config.get(),"quantization") && !requantize)
            throw invalid_argument("Already quantized. Explicit allow_requantize required for lossy conversion");
        output=name+"-native-q"+to_string(level);
        target=(depot.root/output).string();
    }
    string json() const {
        return "{\"task_id\":"+json_quote(id)+",\"model_name\":"+json_quote(name)+",\"model_path\":"+json_quote(source)+
            ",\"oq_level\":"+to_string(level)+",\"group_size\":"+to_string(group)+",\"output_name\":"+json_quote(output)+
            ",\"output_path\":"+json_quote(target)+",\"status\":"+json_quote(status)+",\"phase\":"+json_quote(status)+
            ",\"progress\":"+to_string(progress)+",\"output_size\":"+to_string(size)+",\"error\":"+json_quote(error)+"}";
    }
    void process(Activity& activity,bool estimate){
        auto config=own(json_object_from_file((source+"/config.json").c_str()));
        auto cfg=config.get();
        auto quant=get(cfg,"quantization");
        auto defaults=own(json_object_new_object());
        set_json(defaults.get(),"mode","\"affine\"");
        set_json(defaults.get(),"bits",to_string(level));
        set_json(defaults.get(),"group_size",to_string(group));
        int layers=num(cfg,"num_hidden_layers");
        fs::path staging=fs::path(target).parent_path()/(".converting-"+id);
        vector<fs::path> shards;
        for(auto& f:fs::directory_iterator(source)){
            auto file=f.path().filename().string();
            if(f.is_regular_file() && !f.is_symlink() &&
               (file=="model.safetensors" || (file.starts_with("model-") && file.ends_with(".safetensors"))))
                shards.push_back(f.path());
        }
        if(shards.empty()) throw invalid_argument("Missing source weights");
        if(!estimate && (fs::exists(target) || !fs::create_directory(staging))) throw invalid_argument("Destination exists");
        auto index=own(json_object_new_object());
        size=0;parameters=0;peak=0;
        try{
            for(size_t i=0;i<shards.size();i++){
                auto input=mx::load_safetensors(shards[i].string()).first;
                unordered_map<string,A> weights;
                auto save=[&](const string& key,const A& value){
                    weights.emplace(key,value);
                    set_json(index.get(),key.c_str(),json_quote(shards[i].filename().string()));
                };
                size_t completed=0;
                for(auto& [key,x]:input){
                    if(!estimate){
                        activity.pump();
                        if(cancelled) throw Cancelled{};
                    }
                    completed++;
                    progress=int(95.*(i+double(completed)/input.size())/shards.size());
                    if(key.ends_with(".biases") || key.ends_with(".scales")) continue;
                    bool packed=x.dtype()==mx::uint32;
                    auto p=key.substr(0,key.size()>7?key.size()-7:0);
                    J settings=get(quant,p);
                    if(!settings) settings=quant;
                    int bits=bits_for(p,layers,level);
                    int dimension=x.ndim()==2?x.shape(1):0;
                    if(packed){
                        if(!requantize || !input.contains(p+".scales") || !input.contains(p+".biases") ||
                           text_field(settings,"mode","affine")!="affine") throw invalid_argument("Unsupported packed source");
                        dimension=input.at(p+".scales").shape(1)*num(settings,"group_size");
                    }
                    uint64_t n=dimension?uint64_t(x.shape(0))*dimension:x.size();
                    parameters+=n;
                    bool convert=dimension && dimension%group==0 && key.ends_with(".weight");
                    if(!convert && packed) throw invalid_argument("Requantization shape mismatch");
                    uint64_t bytes=convert?n*bits/8+n/group*4:n*2;
                    size+=bytes;peak=max(peak,bytes+n*2);
                    if(estimate) continue;
                    if(!convert){save(key,mx::astype(x,dtype));continue;}
                    auto raw=packed?mx::dequantize(x,input.at(p+".scales"),input.at(p+".biases"),
                                                num(settings,"group_size"),num(settings,"bits")):x;
                    auto result=mx::quantize(mx::astype(raw,dtype),group,bits);
                    mx::eval(result);
                    save(key,result[0]);save(p+".scales",result[1]);save(p+".biases",result[2]);
                    if(bits!=level) set_json(defaults.get(),p.c_str(),"{\"mode\":\"affine\",\"bits\":"+
                            to_string(bits)+",\"group_size\":"+to_string(group)+"}");
                }
                if(!estimate) mx::save_safetensors((staging/shards[i].filename()).string(),std::move(weights),{{"format","mlx"}});
            }
            if(estimate) return;
            status="saving";progress=96;
            put(cfg,"quantization",defaults.get());
            put(cfg,"quantization_config",defaults.get());
            set_json(cfg,"torch_dtype",dtype==mx::float16?"\"float16\"":"\"bfloat16\"");
            auto write=[&](string name,string data){
                ofstream file(staging/name);
                file<<data;file.close();
                if(!file) throw runtime_error("Failed to write model metadata");
            };
            write("config.json",dump(cfg));
            write("model.safetensors.index.json","{\"metadata\":{\"total_size\":"+to_string(size)+"},\"weight_map\":"+dump(index.get())+"}");
            for(auto& file:fs::directory_iterator(source)){
                auto filename=file.path().filename().string();
                if(file.is_regular_file() && !file.is_symlink() && component(filename) && !fs::exists(staging/filename) &&
                   (filename.ends_with(".json") || filename.ends_with(".txt") || filename.ends_with(".jinja") ||
                    filename=="LICENSE" || filename=="README.md")) fs::copy_file(file.path(),staging/filename);
            }
            activity.pump();
            if(cancelled) throw Cancelled{};
            if(fs::exists(target)) throw invalid_argument("Destination exists");
            fs::rename(staging,target);
            progress=100;status="completed";
        }catch(...){
            if(!estimate){error_code ec;fs::remove_all(staging,ec);}
            throw;
        }
    }
};

struct Converter {
    deque<Conversion> jobs;
    bool control(Http& c){
        if(c.path=="/admin/api/oq/tasks" && c.method=="GET"){
            string list;
            for(auto& job:jobs) list+=(list.empty()?"":",")+job.json();
            c.respond("{\"tasks\":["+list+"]}");return true;
        }
        if(c.method=="POST" && c.path.starts_with("/admin/api/oq/cancel/")){
            for(auto& job:jobs) if(c.path=="/admin/api/oq/cancel/"+job.id){
                job.cancelled=true;c.respond("{\"success\":true}");return true;
            }
            c.error("Unknown task","404 Not Found");return true;
        }
        return false;
    }
    bool route(Http& c,Registry& r,Depot& depot,Activity& activity){
        if(!c.path.starts_with("/admin/api/oq/")) return false;
        if(control(c)) return true;
        if(c.path=="/admin/api/oq/models" && c.method=="GET"){
            auto all=own(json_object_new_array()),sources=own(json_object_new_array());
            for(auto& [name,path]:r.paths){
                auto cfg=own(json_object_from_file((path+"/config.json").c_str()));
                auto type=text_field(cfg.get(),"model_type");
                bool quantized=get(cfg.get(),"quantization");
                string row="{\"name\":"+json_quote(name)+",\"path\":"+json_quote(path)+",\"quantized\":"+(quantized?"true":"false")+"}";
                add_json(all.get(),row);
                if(!quantized && (type=="qwen2" || type=="qwen3")) add_json(sources.get(),row);
            }
            c.respond("{\"all_models\":"+dump(all.get())+",\"models\":"+dump(sources.get())+"}");return true;
        }
        if(c.path=="/admin/api/oq/estimate" && c.method=="GET"){
            auto doc=own(json_object_new_object());
            set_json(doc.get(),"model_path",json_quote(c.params["model_path"]));
            if(c.params.contains("oq_level")){
                auto value=c.params["oq_level"];
                if(value.size()!=1 || !isdigit(value.front())) throw invalid_argument("Invalid level");
                set_json(doc.get(),"oq_level",value);
            }
            if(c.params["allow_requantize"]=="true") set_json(doc.get(),"allow_requantize","true");
            Conversion estimate;
            estimate.configure(r,depot,doc.get());estimate.process(activity,true);
            c.respond("{\"output_size_bytes\":"+to_string(estimate.size)+",\"effective_bpw\":"+
                       to_string(estimate.size*8./max<uint64_t>(1,estimate.parameters))+
                       ",\"largest_tensor_work_bytes\":"+to_string(estimate.peak)+"}");return true;
        }
        if(c.path=="/admin/api/oq/start" && c.method=="POST"){
            Conversion job;
            job.configure(r,depot,c.parse().get());
            if(fs::exists(job.target)) throw invalid_argument("Destination exists");
            auto& current=jobs.emplace_back(std::move(job));
            c.respond("{\"success\":true,\"task\":"+current.json()+"}");shutdown(c.fd,SHUT_WR);
            current.status="quantizing";
            try{current.process(activity,false);r.discover(depot.root);}
            catch(const Cancelled&){current.status="cancelled";}
            catch(const exception& ex){current.error=ex.what();current.status="failed";}
            return true;
        }
        if(c.path.starts_with("/admin/api/oq/task/") && c.method=="DELETE"){
            auto removed=erase_if(jobs,[&](auto& job){return c.path=="/admin/api/oq/task/"+job.id;});
            if(!removed) c.error("Unknown task","404 Not Found");
            else c.respond("{\"success\":true}");
            return true;
        }
        return false;
    }
};
