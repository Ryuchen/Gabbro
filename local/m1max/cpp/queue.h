#pragma once
#include "http.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <poll.h>

struct Inbox {
    mutex lock;
    condition_variable changed;
    deque<shared_ptr<Http>> work,control;
    size_t queued_bytes=0;
    static bool priority(const Http& c){
        return (c.path=="/admin/api/stats" && c.method=="GET") ||
            c.path.starts_with("/admin/api/bench/accuracy/") ||
            c.path=="/admin/api/bench/ane-tune/start" ||
            c.path=="/admin/api/bench/context/start" ||
            (c.path=="/admin/api/bench/start" && c.method=="POST") ||
            (c.path.starts_with("/admin/api/bench/queue/") && c.method=="DELETE") ||
            c.path=="/admin/api/activity" || c.path=="/admin/api/oq/tasks" || c.path.starts_with("/admin/api/oq/cancel/") ||
            (c.path.starts_with("/admin/api/models/") && c.path.ends_with("/abort")) ||
            (c.path.starts_with("/admin/api/bench/") && (c.method=="GET" || c.path.ends_with("/cancel")));
    }
    void read(int listener,SSL_CTX* ctx=nullptr){
        // Browsers preconnect sockets before sending requests. Wait for data
        // before selecting a socket for the blocking HTTP parser.
        vector<pollfd> pending{{listener,POLLIN,0}};
        for(;;){
            if(poll(pending.data(),pending.size(),-1)<0){
                if(errno==EINTR) continue;
                return;
            }
            if(pending.front().revents){
                int fd=accept(listener,nullptr,nullptr);
                if(fd<0){if(errno==EINTR) continue;return;}
                if(pending.size()>64){close(pending[1].fd);pending.erase(pending.begin()+1);}
                pending.push_back({fd,POLLIN,0});
            }
            auto ready=find_if(pending.begin()+1,pending.end(),[](auto& socket){return socket.revents;});
            if(ready==pending.end()) continue;
            auto c=make_shared<Http>(ready->fd);
            pending.erase(ready);
            try{
                try{c->secure(ctx);c->read_request();}
                catch(const invalid_argument& ex){c->error(ex.what(),"400 Bad Request");continue;}
                unique_lock guard(lock);
                auto& queue=priority(*c)?control:work;
                if(queue.size()>=(priority(*c)?32:server_options.requests) || queued_bytes+c->body.size()>max<size_t>(server_options.body,64*1024*1024)){
                    guard.unlock();
                    c->error("Server queue full","503 Service Unavailable");continue;
                }
                queued_bytes+=c->body.size();
                queue.push_back(std::move(c));
                changed.notify_one();
            }catch(const Disconnected&){}
        }
    }
    shared_ptr<Http> next(bool only_control,Clock::time_point deadline=Clock::time_point::max()){
        unique_lock guard(lock);
        if(only_control && control.empty()) return {};
        auto ready=[&]{return !work.empty() || !control.empty();};
        if(deadline==Clock::time_point::max()) changed.wait(guard,ready);
        else if(!changed.wait_until(guard,deadline,ready)) return {};
        auto& queue=control.empty()?work:control;
        auto c=queue.front();
        queue.pop_front();
        queued_bytes-=c->body.size();
        return c;
    }
    size_t waiting(){
        lock_guard guard(lock);
        return work.size();
    }
};
