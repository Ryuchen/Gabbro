#pragma once
#include "args.h"
namespace cli {
struct Child {
    int fd=-1;
    pid_t pid=-1;
    explicit Child(Strings args,const map<string,string>& overrides={}){
        int sockets[2];
        if(socketpair(AF_UNIX,SOCK_STREAM,0,sockets))throw runtime_error(strerror(errno));
        fd=sockets[0];
        fcntl(fd,F_SETFD,FD_CLOEXEC);
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        for(int dst:{0,1})posix_spawn_file_actions_adddup2(&actions,sockets[1],dst);
        posix_spawn_file_actions_addclose(&actions,sockets[1]);
        auto av=pointers(args);
        Strings vars;
        for(auto p=*_NSGetEnviron();*p;p++){
            string entry=*p;
            if(!overrides.contains(entry.substr(0,entry.find('='))))vars.push_back(entry);
        }
        for(auto& [key,v]:overrides)vars.push_back(key+"="+v);
        auto environment=pointers(vars);
        int err=posix_spawnp(&pid,av[0],&actions,nullptr,av.data(),environment.data());
        posix_spawn_file_actions_destroy(&actions);
        close(sockets[1]);
        if(err){close(fd);throw runtime_error(strerror(err));}
    }
    Child(const Child&)=delete;
    ~Child(){
        if(pid>0){kill(pid,SIGKILL);waitpid(pid,nullptr,0);}
        close(fd);
    }
    void command(const string& line){
        for(size_t offset=0;offset<line.size();){
            auto written=send(fd,line.data()+offset,line.size()-offset,0);
            if(written<0&&errno==EINTR)continue;
            if(written<=0)throw runtime_error("Worker disconnected");
            offset+=written;
        }
    }
    Json receive(string type,double timeout){
        auto start=Clock::now();
        string line;
        while(line.size()<(type.empty()?4194304:65536)){
            pollfd p{fd,POLLIN,0};
            auto left=timeout-seconds(start);
            if(left<=0||poll(&p,1,int(min(2147483647.,ceil(left*1000))))<=0)throw runtime_error("Worker timed out");
            char c;
            if(recv(fd,&c,1,0)!=1)throw runtime_error("Worker exited prematurely");
            if(c=='\n')break;
            line+=c;
        }
        auto msg=own(json_tokener_parse(line.c_str()));
        if(!msg||(!type.empty()&&value(msg.get(),"type")!=type))throw runtime_error("Unexpected worker event");
        return msg;
    }
    void finish(double timeout){
        auto start=Clock::now();
        for(;;){
            int status;
            if(waitpid(pid,&status,WNOHANG)==pid){
                pid=-1;
                if(status)throw runtime_error("Worker failed");
                return;
            }
            if(seconds(start)>timeout)throw runtime_error("Worker exit timed out");
            this_thread::sleep_for(chrono::milliseconds(2));
        }
    }
};
}
