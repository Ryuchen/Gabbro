#pragma once
#include "protocols.h"
#include <CommonCrypto/CommonDigest.h>
#include <curl/curl.h>
#include <atomic>
#include <future>
#include <mutex>
#include <set>

namespace fs=std::filesystem;
inline string text_field(J obj,const string& name,string fallback=""){
    return get(obj,name)?str(get(obj,name)):fallback;
}
inline bool component(const string& name){
    return !name.empty() && name.size()<=192 && name.front()!='.' &&
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")==string::npos;
}
inline string uid(){
    unsigned char bytes[16];
    arc4random_buf(bytes,sizeof bytes);
    string result;
    for(auto byte:bytes){
        char hex[3];
        snprintf(hex,sizeof hex,"%02x",byte);
        result+=hex;
    }
    return result;
}
inline string encode_url(const string& raw){
    unique_ptr<char,decltype(&curl_free)> encoded(curl_easy_escape(nullptr,raw.data(),int(raw.size())),curl_free);
    if(!encoded) throw runtime_error("URL encoding failed");
    return encoded.get();
}

struct Transfer {
    ofstream output;
    string body;
    CC_SHA256_CTX hash;
    atomic<uint64_t>* bytes=nullptr;
    FILE* upload=nullptr;
    uint64_t upload_size=0;
    string post_type;
    long status=0;
    atomic<bool>* cancelled=nullptr;
    uint64_t remaining=16*1024*1024;
    static size_t receive(char* data,size_t n,size_t count,void* context){
        auto& self=*static_cast<Transfer*>(context);
        size_t size=n*count;
        if(size>self.remaining || (self.cancelled && *self.cancelled)) return 0;
        self.remaining-=size;
        if(self.bytes){
            if(!self.output.write(data,size)) return 0;
            CC_SHA256_Update(&self.hash,data,CC_LONG(size));
            *self.bytes+=size;
        }else self.body.append(data,size);
        return size;
    }
    static int progress(void* context,curl_off_t,curl_off_t,curl_off_t,curl_off_t){
        auto self=static_cast<Transfer*>(context);
        return self->cancelled && *self->cancelled;
    }
    void fetch(const string& url,const string& token,const string& payload="",const string& header="Authorization: Bearer "){
        unique_ptr<CURL,decltype(&curl_easy_cleanup)> handle(curl_easy_init(),curl_easy_cleanup);
        auto h=handle.get();
        if(!h) throw runtime_error("No HTTP client");
        if(token.find_first_of("\r\n")!=string::npos) throw invalid_argument("Invalid provider token");
        unique_ptr<curl_slist,decltype(&curl_slist_free_all)> headers(
            token.empty()?nullptr:curl_slist_append(nullptr,(header+token).c_str()),curl_slist_free_all);
        if(!payload.empty()){
            auto type="Content-Type: "+(post_type.empty()?"application/json":post_type);
            auto list=curl_slist_append(headers.get(),type.c_str());
            if(!list) throw runtime_error("Cannot initialize provider headers");
            if(!headers) headers.reset(list);
            if(post_type.empty()) curl_easy_setopt(h,CURLOPT_CUSTOMREQUEST,"PUT");
            curl_easy_setopt(h,CURLOPT_POSTFIELDSIZE_LARGE,curl_off_t(payload.size()));
            curl_easy_setopt(h,CURLOPT_POSTFIELDS,payload.c_str());
        }
        curl_easy_setopt(h,CURLOPT_URL,url.c_str());
        curl_easy_setopt(h,CURLOPT_USERAGENT,"Gabbro");
        if(upload){
            curl_easy_setopt(h,CURLOPT_UPLOAD,1L);
            curl_easy_setopt(h,CURLOPT_READDATA,upload);
            curl_easy_setopt(h,CURLOPT_INFILESIZE_LARGE,curl_off_t(upload_size));
        }else if(!bytes) curl_easy_setopt(h,CURLOPT_TIMEOUT,20L);
        curl_easy_setopt(h,CURLOPT_HTTPHEADER,headers.get());
        curl_easy_setopt(h,CURLOPT_FOLLOWLOCATION,!upload && payload.empty() && header=="Authorization: Bearer "?1L:0L);
        curl_easy_setopt(h,CURLOPT_MAXREDIRS,5L);
        if(!server_options.ca.empty())curl_easy_setopt(h,CURLOPT_CAINFO,server_options.ca.c_str());
        curl_easy_setopt(h,CURLOPT_REDIR_PROTOCOLS_STR,"https");
        curl_easy_setopt(h,CURLOPT_FAILONERROR,1L);
        curl_easy_setopt(h,CURLOPT_NOSIGNAL,1L);
        curl_easy_setopt(h,CURLOPT_CONNECTTIMEOUT,15L);
        curl_easy_setopt(h,CURLOPT_LOW_SPEED_LIMIT,1L);
        curl_easy_setopt(h,CURLOPT_LOW_SPEED_TIME,60L);
        curl_easy_setopt(h,CURLOPT_WRITEFUNCTION,receive);
        curl_easy_setopt(h,CURLOPT_WRITEDATA,this);
        curl_easy_setopt(h,CURLOPT_XFERINFOFUNCTION,progress);
        curl_easy_setopt(h,CURLOPT_XFERINFODATA,this);
        curl_easy_setopt(h,CURLOPT_NOPROGRESS,0L);
        auto code=curl_easy_perform(h);
        curl_easy_getinfo(h,CURLINFO_RESPONSE_CODE,&status);
        if(code!=CURLE_OK || status<200 || status>=300)
            throw runtime_error("Provider HTTP "+to_string(status)+" "+curl_easy_strerror(code));
    }
    static Json meta(const string& url,const string& token=""){
        Transfer t;
        t.fetch(url,token);
        return own(json_tokener_parse(t.body.c_str()));
    }
    void file(const fs::path& path,const string& url,const string& token,uint64_t size,const string& sha){
        CC_SHA256_Init(&hash);
        remaining=size;
        output.open(path,ios::binary);
        if(!output) throw runtime_error("Cannot create staged file");
        fetch(url,token);
        output.close();
        if(!output || remaining) throw runtime_error("Incomplete file");
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest,&hash);
        string actual;
        for(auto byte:digest){
            char pair[3];
            snprintf(pair,sizeof pair,"%02x",byte);
            actual+=pair;
        }
        if(!sha.empty() && sha!=actual) throw runtime_error("Model checksum failed");
    }
};

struct Depot {
    struct File {string name,sha;uint64_t size;};
    struct Info {string revision;vector<File> files;uint64_t size=0;};
    struct Task {
        string id=uid(),repo,provider;
        set<string> selected;
        atomic<bool> cancel=false;
        atomic<uint64_t> total=0,bytes=0;
        mutex lock;
        string status="pending",error;
        int retries=0;
        time_t created=time(nullptr),finished=0;
        future<void> job;
        bool active(){return job.valid() && job.wait_for(chrono::seconds(0))!=future_status::ready;}
        string json(){
            lock_guard guard(lock);
            auto count=bytes.load(),size=total.load();
            auto elapsed=max<time_t>(1,(finished?finished:time(nullptr))-created);
            auto speed=finished?0:count/elapsed;
            return "{\"task_id\":"+json_quote(id)+",\"repo_id\":"+json_quote(repo)+",\"status\":"+json_quote(status)+
                ",\"model_id\":"+json_quote(repo)+",\"error\":"+json_quote(error)+",\"progress\":"+to_string(size?100.*count/size:0)+
                ",\"total_size\":"+to_string(size)+",\"downloaded_size\":"+to_string(count)+",\"retry_count\":"+to_string(retries)+
                ",\"created_at\":"+to_string(created)+",\"completed_at\":"+to_string(finished)+",\"speed_bps\":"+to_string(speed)+
                ",\"eta_seconds\":"+(speed?to_string((size-count)/speed):"null")+"}";
        }
    };
    fs::path root;
    map<string,unique_ptr<Task>> tasks;
    static string basename(const string& repo){
        auto slash=repo.find('/');
        if(slash==string::npos || !component(repo.substr(0,slash)) || !component(repo.substr(slash+1)))
            throw invalid_argument("Expected organization/model");
        auto name=repo.substr(slash+1);
        if(!Weights::repository(name)) throw invalid_argument(Weights::requirement);
        return name;
    }
    static Info info(const string& repo,const string& provider,const string& token){
        basename(repo);
        bool hf=provider=="hf";
        auto meta=Transfer::meta(hf?server_options.hf+"/api/models/"+repo+"?blobs=true":
            server_options.ms+"/api/v1/models/"+repo+"/repo/files?Revision=master&Recursive=true",token);
        auto files=hf?get(meta.get(),"siblings"):get(get(meta.get(),"Data"),"Files");
        Info result;
        result.revision=hf?str(get(meta.get(),"sha")):"master";
        if(!component(result.revision)) throw runtime_error("Invalid model revision");
        for(size_t i=0;i<length(files);i++){
            auto row=element(files,i);
            string name=str(get(row,hf?"rfilename":"Path"));
            if(!component(name) || !(name.ends_with(".safetensors") || name.ends_with(".json") ||
                name.ends_with(".model") || name.ends_with(".txt") || name.ends_with(".jinja") ||
                name=="README.md" || name=="LICENSE")) continue;
            uint64_t size=json_object_get_uint64(get(row,hf?"size":"Size"));
            auto sha=hf?text_field(get(row,"lfs"),"sha256"):text_field(row,"Sha256");
            if(size>UINT64_MAX-result.size) throw runtime_error("Model too large");
            result.files.push_back({name,sha,size});
            result.size+=size;
        }
        if(!result.size) throw invalid_argument("No supported model files");
        return result;
    }
    static string file_hash(const fs::path& path){
        ifstream input(path,ios::binary);
        CC_SHA256_CTX hash;
        CC_SHA256_Init(&hash);
        vector<char> buf(1<<20);
        while(input.read(buf.data(),buf.size()) || input.gcount())
            CC_SHA256_Update(&hash,buf.data(),CC_LONG(input.gcount()));
        if(!input.eof()) throw runtime_error("Cannot hash model file");
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest,&hash);
        string result;
        for(auto byte:digest){
            char pair[3];
            snprintf(pair,sizeof pair,"%02x",byte);
            result+=pair;
        }
        return result;
    }
    void start(Task& t,const string& token){
        auto name=basename(t.repo);
        if(fs::exists(root/name)) throw invalid_argument("Model exists");
        for(auto& [key,other]:tasks)
            if(other->active() && name==basename(other->repo)) throw invalid_argument("Already downloading");
        t.cancel=false;t.total=t.bytes=0;t.created=time(nullptr);t.finished=0;t.error.clear();t.status="pending";
        t.job=async(launch::async,[this,&t,name,token]{
            auto stage=root/(".partial-"+t.id);
            bool created=false;
            try{
                {lock_guard guard(t.lock);t.status="downloading";}
                auto data=info(t.repo,t.provider,token);
                uint64_t total=0;
                size_t matches=0;
                for(auto& f:data.files) if(t.selected.empty() || t.selected.contains(f.name)){total+=f.size;matches++;}
                if(!total || (!t.selected.empty() && matches!=t.selected.size())) throw invalid_argument("Unknown file selection");
                t.total=total;
                fs::create_directories(root);
                if(fs::space(root).available<total) throw runtime_error("Insufficient disk space");
                if(!fs::create_directory(stage)) throw runtime_error("Staging directory exists");
                created=true;
                for(auto& f:data.files){
                    if(!t.selected.empty() && !t.selected.contains(f.name)) continue;
                    if(t.cancel) throw runtime_error("Cancelled");
                    Transfer download;
                    download.bytes=&t.bytes;
                    download.cancelled=&t.cancel;
                    auto url=t.provider=="hf"?server_options.hf+"/"+t.repo+"/resolve/"+data.revision+"/"+f.name:
                        server_options.ms+"/models/"+t.repo+"/resolve/master/"+f.name;
                    download.file(stage/f.name,url,token,f.size,f.sha);
                }
                ofstream origin(stage/".source");
                origin<<t.repo<<"\n"<<data.revision<<"\n"<<t.provider<<"\n";
                origin.close();
                if(!origin || t.cancel || fs::exists(root/name)) throw runtime_error("Cannot publish model");
                if(!Weights::available(stage)) throw invalid_argument(Weights::requirement);
                fs::rename(stage,root/name);
                lock_guard guard(t.lock);t.status="completed";t.finished=time(nullptr);
            }catch(const exception& ex){
                error_code ec;
                if(created) fs::remove_all(stage,ec);
                lock_guard guard(t.lock);
                t.status=t.cancel?"cancelled":"failed";t.error=ex.what();t.finished=time(nullptr);
            }
        });
    }
    bool route(Http& c){
        if(!c.path.starts_with("/admin/api/hf/") && !c.path.starts_with("/admin/api/ms/")) return false;
        string provider=c.path.substr(11,2),op=c.path.substr(14);
        bool hf=provider=="hf";
        if(hf && op=="updates" && c.method=="POST"){
            auto doc=c.parse();
            auto repos=get(doc.get(),"repo_ids");
            if(length(repos)>32) throw invalid_argument("Check at most 32 repositories");
            auto token=text_field(doc.get(),"hf_token",c.hf_token);
            string updates,failed;
            set<string> checked;
            for(size_t i=0;i<length(repos);i++){
                auto repo=str(element(repos,i));
                auto dir=root/basename(repo);
                if(fs::is_symlink(dir)) continue;
                ifstream source(dir/".source");
                string id,revision,origin;
                if(!(source>>id>>revision>>origin) || id!=repo || origin!="hf" || !checked.insert(id).second) continue;
                try{
                    auto remote=info(repo,"hf",token);
                    size_t count=0;
                    uint64_t bytes=0;
                    for(auto& f:remote.files){
                        auto file=dir/f.name;
                        if(fs::is_regular_file(file) && fs::file_size(file)==f.size &&
                           (revision==remote.revision || (!f.sha.empty() && file_hash(file)==f.sha))) continue;
                        count++;bytes+=f.size;
                    }
                    if(count) updates+=(updates.empty()?"":",")+json_quote(id)+":{\"files\":"+to_string(count)+
                                       ",\"size\":"+to_string(bytes)+"}";
                }catch(const exception&){failed+=(failed.empty()?"":",")+json_quote(id);}
            }
            c.respond("{\"updates\":{"+updates+"},\"failed\":["+failed+"],\"checked\":"+to_string(checked.size())+"}");
        }else if(op=="tasks" && c.method=="GET"){
            string list;
            for(auto& [id,t]:tasks) if(t->provider==provider) list+=(list.empty()?"":",")+t->json();
            c.respond("{\"tasks\":["+list+"]}");
        }else if(op=="download" && c.method=="POST"){
            auto doc=c.parse();
            auto task=make_unique<Task>();
            task->repo=str(get(doc.get(),hf?"repo_id":"model_id"));
            task->provider=provider;
            if(auto files=get(doc.get(),"files"))
                for(size_t i=0;i<length(files);i++) task->selected.insert(str(element(files,i)));
            start(*task,text_field(doc.get(),hf?"hf_token":"ms_token",c.hf_token));
            auto id=task->id;
            tasks.emplace(id,std::move(task));
            c.respond("{\"success\":true,\"task\":"+tasks.at(id)->json()+"}");
        }else if(op=="model-info" && c.method=="GET"){
            auto repo=c.params[hf?"repo_id":"model_id"];
            auto data=info(repo,provider,c.hf_token);
            string list;
            for(auto& f:data.files)
                list+=(list.empty()?"":",")+string("{\"name\":")+json_quote(f.name)+",\"size\":"+to_string(f.size)+"}";
            c.respond("{\"repo_id\":"+json_quote(repo)+",\"name\":"+json_quote(repo)+",\"files\":["+list+"],\"size\":"+to_string(data.size)+"}");
        }else if(op=="status" && !hf && c.method=="GET"){
            c.respond("{\"available\":true}");
        }else if(op.find('/')!=string::npos && !op.starts_with("models/")){
            auto pos=op.find('/');
            auto it=tasks.find(op.substr(pos+1));
            if(it==tasks.end() || it->second->provider!=provider){c.error("Unknown task","404 Not Found");return true;}
            auto& t=*it->second;
            if(op.starts_with("cancel/") && c.method=="POST") t.cancel=true;
            else if(t.active()) throw invalid_argument("Task still running");
            else if(op.starts_with("task/") && c.method=="DELETE") tasks.erase(it);
            else if(op.starts_with("retry/") && c.method=="POST"){
                auto doc=c.body.empty()?own(json_object_new_object()):c.parse();
                start(t,text_field(doc.get(),hf?"hf_token":"ms_token",c.hf_token));t.retries++;
                c.respond("{\"success\":true,\"task\":"+t.json()+"}");return true;
            }else return false;
            c.respond("{\"success\":true}");
        }else return false;
        return true;
    }
};
