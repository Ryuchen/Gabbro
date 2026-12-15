#pragma once
#include "settings.h"
#include <spawn.h>
#include <crt_externs.h>

struct Maintenance {
    char** args=nullptr;
    vector<future<void>> jobs;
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
