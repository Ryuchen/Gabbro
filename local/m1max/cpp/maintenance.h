#pragma once
#include "settings.h"
#include <spawn.h>
#include <crt_externs.h>

struct Maintenance {
    char** args=nullptr;
    mutex update_lock;
    string update;
    time_t checked=0;
    vector<future<void>> jobs;
    static optional<array<unsigned,3>> version(string_view tag){
        if(tag.starts_with("v")) tag.remove_prefix(1);
        array<unsigned,3> parts{};
        for(unsigned i=0;i<3;i++){
            auto end=tag.find('.');
            if((end==string_view::npos)!=(i==2)) return nullopt;
            auto digits=tag.substr(0,end);
            auto result=from_chars(digits.data(),digits.data()+digits.size(),parts[i]);
            if(result.ec!=errc{} || result.ptr!=digits.data()+digits.size()) return nullopt;
            if(i<2) tag.remove_prefix(end+1);
        }
        return parts;
    }
    string releases(){
        lock_guard guard(update_lock);
        if(checked && time(nullptr)-checked<86400) return update;
        string none=R"({"update_available":false,"latest_version":null,"release_url":null,"update_channel":"stable"})";
        try{
            for(int page=1;;page++){
                auto list=Transfer::meta("https://api.github.com/repos/jundot/omlx/releases?per_page=20&page="+to_string(page));
                string latest,url;
                for(size_t i=0;i<length(list.get());i++){
                    J release=element(list.get(),i);
                    if(flag(release,"draft") || flag(release,"prerelease")) continue;
                    auto name=text_field(release,"tag_name");
                    if(version(name)>version(latest)){
                        latest=name;
                        url=text_field(release,"html_url");
                    }
                }
                if(latest.empty() && length(list.get())==20) continue;
                if(version(latest)>version(native_version)){
                    if(latest.starts_with("v")) latest.erase(0,1);
                    none="{\"update_available\":true,\"update_channel\":\"stable\",\"latest_version\":"+
                         json_quote(latest)+",\"release_url\":"+json_quote(url)+"}";
                }
                checked=time(nullptr);
                return update=none;
            }
        }catch(const runtime_error& e){
            cerr<<"Release check: "<<e.what()<<endl;
            return none;
        }
    }
    void submit(shared_ptr<Http> request,function<string()> fn){
        erase_if(jobs,[](auto& job){return job.wait_for(chrono::seconds(0))==future_status::ready;});
        if(jobs.size()>=4){request->error("Catalogue busy","429 Too Many Requests");return;}
        jobs.push_back(async(launch::async,[c=std::move(request),work=std::move(fn)]{
            try{
                try{c->respond(work());}
                catch(const invalid_argument& e){c->error(e.what(),"400 Bad Request");}
                catch(const runtime_error& e){c->error(e.what(),"502 Bad Gateway");}
            }catch(const Disconnected&){}
        }));
    }
    void restart(Http& c,Depot& depot){
        for(auto& [id,t]:depot.tasks) if(t->active()){
            c.error("Wait for downloads before restarting","409 Conflict");return;
        }
        if(!args || access(args[0],X_OK)){
            c.error("Server executable unavailable","503 Service Unavailable");return;
        }
        posix_spawnattr_t attr;
        if(posix_spawnattr_init(&attr)) throw runtime_error("Cannot initialize restart");
        posix_spawn_file_actions_t actions;
        if(posix_spawn_file_actions_init(&actions)){
            posix_spawnattr_destroy(&attr);
            throw runtime_error("Cannot initialize restart actions");
        }
        int rc=posix_spawnattr_setflags(&attr,POSIX_SPAWN_SETEXEC|POSIX_SPAWN_CLOEXEC_DEFAULT);
        for(int fd:{0,1,2}) if(!rc && fcntl(fd,F_GETFD)!=-1)
            rc=posix_spawn_file_actions_addinherit_np(&actions,fd);
        if(!rc){
            c.respond(R"({"status":"restarting","supervisor":"native-exec","expected_downtime_seconds":7})","202 Accepted");
            shutdown(c.fd,SHUT_WR);
            rc=posix_spawn(nullptr,args[0],&actions,&attr,args,*_NSGetEnviron());
        }
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attr);
        if(c.started) cerr<<"Restart failed: "<<strerror(rc)<<endl;
        else c.error("Restart unavailable","503 Service Unavailable");
    }
};
