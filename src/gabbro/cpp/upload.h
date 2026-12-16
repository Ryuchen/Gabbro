#pragma once
#include "maintenance.h"

inline string base64_bytes(const string& raw){
    static constexpr char abc[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    string out;
    unsigned bits=0,n=0;
    for(unsigned char c:raw){
        bits=(bits<<8)|c;
        n+=8;
        while(n>=6){n-=6;out+=abc[(bits>>n)&63];}
    }
    if(n) out+=abc[(bits<<(6-n))&63];
    while(out.size()%4) out+='=';
    return out;
}

struct Uploads {
    using File=unique_ptr<FILE,decltype(&fclose)>;
    static File open_file(const fs::path& path){
        int fd=open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK);
        struct stat st{};
        if(fd<0) throw runtime_error("Cannot open upload file");
        FILE* file=nullptr;
        if(!fstat(fd,&st) && S_ISREG(st.st_mode)) file=fdopen(fd,"rb");
        if(!file){close(fd);throw runtime_error("Invalid upload file");}
        return File(file,fclose);
    }
    static string read(const fs::path& path){
        auto file=open_file(path);
        auto n=fs::file_size(path);
        if(n>16*1024*1024) throw runtime_error("Metadata exceeds 16 MiB");
        string result(n,0);
        if(fread(result.data(),1,n,file.get())!=n) throw runtime_error("Metadata changed while reading");
        return result;
    }
    static bool include(const fs::path& file){
        static const set<string> names={"config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
            "model.safetensors.index.json","preprocessor_config.json","processor_config.json","chat_template.jinja",
            "special_tokens_map.json","tokenizer.model","merges.txt","vocab.json","LICENSE","added_tokens.json"};
        string name=file.filename().string();
        return names.contains(name) || (component(name) && name.ends_with(".safetensors"));
    }
    static string identity(const string& token){
        if(token.empty()) throw invalid_argument("Save a Hugging Face write token first");
        try{
            auto who=Transfer::meta(server_options.hf+"/api/whoami-v2",token);
            if(text_field(get(get(who.get(),"auth"),"accessToken"),"role")=="read")
                throw invalid_argument("The token is read-only");
            auto orgs=own(json_object_new_array());
            auto list=get(who.get(),"orgs");
            for(size_t i=0;i<length(list);i++)
                add_json(orgs.get(),"{\"name\":"+json_quote(text_field(element(list,i),"name"))+"}");
            return "{\"username\":"+json_quote(str(get(who.get(),"name")))+",\"orgs\":"+dump(orgs.get())+"}";
        }catch(const runtime_error&){throw invalid_argument("Hugging Face token validation failed");}
    }
    static string size_label(uint64_t bytes){
        char text[48];
        snprintf(text,sizeof text,"%.2f GiB",bytes/1073741824.);
        return text;
    }
    struct Task {
        string id=uid(),repo,name,dir,readme;
        bool restricted=false;
        atomic<bool> cancel=false;
        mutable mutex lock;
        uint64_t total=0,done=0;
        time_t created=time(nullptr),finished=0;
        string status="pending",error;
        future<void> job;
        bool busy() const {return job.valid() && job.wait_for(chrono::seconds(0))!=future_status::ready;}
        string json() const {
            lock_guard guard(lock);
            return "{\"task_id\":"+json_quote(id)+",\"model_name\":"+json_quote(name)+",\"model_path\":"+json_quote(dir)+
                ",\"repo_id\":"+json_quote(repo)+",\"status\":"+json_quote(status)+",\"error\":"+json_quote(error)+
                ",\"total_size\":"+to_string(total)+",\"total_size_formatted\":"+json_quote(size_label(total))+
                ",\"progress\":"+to_string(status=="completed"?100.:min(99.,100.*done/max<uint64_t>(1,total)))+
                ",\"created_at\":"+to_string(created)+",\"started_at\":"+to_string(created)+",\"completed_at\":"+to_string(finished)+
                ",\"repo_url\":"+json_quote(server_options.hf+"/"+repo)+"}";
        }
        void check() const {if(cancel) throw runtime_error("Cancelled");}
        string post(const string& path,const string& token,const string& body,const string& type="application/json"){
            check();
            Transfer t;t.cancelled=&cancel;t.post_type=type;
            t.fetch(server_options.hf+"/"+path,token,body);
            return t.body;
        }
        string lfs(const fs::path& path,const string& token,uint64_t size){
            auto file=open_file(path);
            vector<char> block(1024*1024);
            CC_SHA256_CTX hash;
            CC_SHA256_Init(&hash);
            uint64_t used=0;
            while(auto n=fread(block.data(),1,block.size(),file.get())){
                check();CC_SHA256_Update(&hash,block.data(),CC_LONG(n));used+=n;
            }
            if(ferror(file.get()) || used!=size) throw runtime_error("Weight changed during upload");
            if(fseek(file.get(),0,SEEK_SET)) throw runtime_error("Cannot rewind upload file");
            unsigned char digest[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256_Final(digest,&hash);
            string oid;
            for(auto ch:digest){char hex[3];snprintf(hex,sizeof hex,"%02x",ch);oid+=hex;}
            string blob="\"oid\":"+json_quote(oid)+",\"size\":"+to_string(size);
            auto response=post(repo+".git/info/lfs/objects/batch",token,
                "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{"+blob+"}]}",
                "application/vnd.git-lfs+json");
            auto result=own(json_tokener_parse(response.c_str()));
            auto objects=get(result.get(),"objects");
            if(length(objects)!=1) throw runtime_error("Invalid LFS response");
            auto object=element(objects,0);
            if(get(object,"error") || text_field(object,"oid")!=oid) throw runtime_error("LFS rejected object");
            if(auto actions=get(object,"actions")){
                auto target=text_field(get(actions,"upload"),"href");
                if(!target.starts_with("https://") || target.find_first_of("\r\n\t ")!=string::npos)
                    throw runtime_error("Invalid LFS target");
                auto domain=target.substr(8,target.find('/',8)-8);
                if(domain.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.")!=string::npos ||
                   !(domain=="huggingface.co" || domain.ends_with(".huggingface.co") ||
                     domain.ends_with(".hf.co") || domain.ends_with(".amazonaws.com")))
                    throw runtime_error("Unrecognized LFS storage host");
                Transfer transfer;
                transfer.upload=file.get();transfer.upload_size=size;transfer.cancelled=&cancel;
                transfer.fetch(target,"");
                if(auto verify=get(actions,"verify")){
                    string href=text_field(verify,"href");
                    string prefix=server_options.hf+"/";
                    if(!href.starts_with(prefix)) throw runtime_error("Unknown LFS verification host");
                    post(href.substr(prefix.size()),token,"{"+blob+"}");
                }
            }
            return "{\"key\":\"lfsFile\",\"value\":{\"algo\":\"sha256\",\"path\":"+json_quote(path.filename().string())+","+blob+"}}\n";
        }
        static string metadata(const string& name,const string& body){
            return "{\"key\":\"file\",\"value\":{\"path\":"+json_quote(name)+",\"encoding\":\"base64\",\"content\":"+
                json_quote(base64_bytes(body))+"}}\n";
        }
        void run(const string& token){
            try{
                {lock_guard guard(lock);status="uploading";}
                identity(token);
                vector<pair<fs::path,uint64_t>> files;
                uint64_t bytes=0;
                bool weights=false;
                for(auto& f:fs::directory_iterator(dir)) if(include(f.path()) && !f.is_symlink() && f.is_regular_file()){
                    auto size=f.file_size();
                    files.emplace_back(f.path(),size);
                    bytes+=size;
                    weights|=f.path().extension()==".safetensors";
                }
                if(!weights) throw runtime_error("No model weights to upload");
                {lock_guard guard(lock);total=bytes;}
                auto slash=repo.find('/');
                Transfer create;
                create.cancelled=&cancel;create.post_type="application/json";
                try{
                    create.fetch(server_options.hf+"/api/repos/create",token,
                        "{\"type\":\"model\",\"name\":"+json_quote(repo.substr(slash+1))+
                        ",\"organization\":"+json_quote(repo.substr(0,slash))+",\"private\":"+(restricted?"true":"false")+"}");
                }catch(const runtime_error&){
                    if(create.status!=409) throw;
                    auto existing=Transfer::meta(server_options.hf+"/api/models/"+repo,token);
                    if(restricted && !flag(existing.get(),"private")) throw runtime_error("Existing repository is public");
                }
                string body="{\"key\":\"header\",\"value\":{\"summary\":\"Upload MLX model\",\"description\":\"\"}}\n";
                if(!readme.empty()) body+=metadata("README.md",readme);
                for(auto& [path,size]:files){
                    check();
                    if(path.extension()==".safetensors" || size>10*1024*1024) body+=lfs(path,token,size);
                    else body+=metadata(path.filename().string(),read(path));
                    lock_guard guard(lock);done+=size;
                }
                auto response=post("api/models/"+repo+"/commit/main",token,body,"application/x-ndjson");
                auto result=own(json_tokener_parse(response.c_str()));
                if(!get(result.get(),"commitUrl")) throw runtime_error("No verified commit");
                lock_guard guard(lock);finished=time(nullptr);status="completed";
            }catch(const exception& e){
                lock_guard guard(lock);finished=time(nullptr);
                status=cancel?"cancelled":"failed";error=e.what();
            }
        }
    };
    map<string,unique_ptr<Task>> tasks;
    bool busy(const string& name="") const {
        for(auto& [id,t]:tasks) if((name.empty() || t->name==name) && t->busy()) return true;
        return false;
    }
    bool route(Http& c,Registry& models,Maintenance& maintenance,shared_ptr<Http> incoming){
        string prefix="/admin/api/upload/";
        if(!c.path.starts_with(prefix)) return false;
        string op=c.path.substr(prefix.size());
        if(op=="oq-models" && c.method=="GET"){
            auto all=own(json_object_new_array()),oq=own(json_object_new_array());
            for(auto& [id,dir]:models.paths){
                uint64_t size=0;
                for(auto& f:fs::directory_iterator(dir)) if(!f.is_symlink() && f.is_regular_file() && include(f.path())) size+=f.file_size();
                string row="{\"name\":"+json_quote(id)+",\"path\":"+json_quote(dir)+",\"size\":"+to_string(size)+
                    ",\"size_formatted\":"+json_quote(size_label(size))+",\"has_readme\":"+(fs::is_regular_file(dir+"/README.md")?"true":"false")+"}";
                add_json(all.get(),row);
                if(id.find("oQ")!=string::npos) add_json(oq.get(),row);
            }
            c.respond("{\"all_models\":"+dump(all.get())+",\"oq_models\":"+dump(oq.get())+"}");
        }else if(op=="tasks" && c.method=="GET"){
            auto rows=own(json_object_new_array());
            for(auto& [id,t]:tasks) add_json(rows.get(),t->json());
            c.respond("{\"tasks\":"+dump(rows.get())+"}");
        }else if(c.method=="POST" && (op=="validate-token" || op=="start")){
            auto doc=c.parse();J req=doc.get();
            string token=text_field(req,"hf_token");
            if(token.empty()) token=c.hf_token;
            if(token.empty()) throw invalid_argument("Save a Hugging Face write token first");
            if(op=="validate-token"){
                maintenance.submit(std::move(incoming),[token]{return identity(token);});return true;
            }
            auto task=make_unique<Task>();
            task->repo=text_field(req,"repo_id");
            Depot::basename(task->repo);
            task->dir=text_field(req,"model_path");
            for(auto& [id,path]:models.paths) if(task->dir==path) task->name=id;
            if(task->name.empty() || !fs::is_regular_file(task->dir+"/config.json")) throw invalid_argument("Expected a registered model");
            for(auto& [id,t]:tasks) if(t->busy() && (task->repo==t->repo || task->dir==t->dir))
                throw invalid_argument("Upload already running");
            auto src=text_field(req,"readme_source_path");
            if(!src.empty()){
                bool known=false;
                for(auto& [id,path]:models.paths) if(src==path) known=true;
                if(!known) throw invalid_argument("Expected a registered README source");
                task->readme=read(src+"/README.md");
            }else if(fs::is_regular_file(task->dir+"/README.md")) task->readme=read(task->dir+"/README.md");
            else if(flag(req,"auto_readme",true)) task->readme="# "+task->name+"\n\nMLX model for Apple Silicon.\n";
            if(flag(req,"redownload_notice")) task->readme+="\nPlease download the updated weights before loading this model.\n";
            task->restricted=flag(req,"private");
            auto& t=*task;
            tasks.emplace(t.id,std::move(task));
            t.job=async(launch::async,[&t,token]{t.run(token);});
            c.respond("{\"success\":true,\"task\":"+t.json()+"}");
        }else if((op.starts_with("cancel/") && c.method=="POST") || (op.starts_with("task/") && c.method=="DELETE")){
            auto it=tasks.find(op.substr(op.find('/')+1));
            if(it==tasks.end()){c.error("Unknown upload","404 Not Found");return true;}
            if(c.method=="DELETE"){
                if(it->second->busy()) throw invalid_argument("Upload still running");
                tasks.erase(it);
            }else it->second->cancel=true;
            c.respond(R"({"success":true})");
        }else return false;
        return true;
    }
};
