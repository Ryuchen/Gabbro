#pragma once
#include "http.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

struct Inbox {
    mutex lock;
    condition_variable changed;
    deque<shared_ptr<Http>> work,control;
    size_t queued_bytes=0;
    static bool priority(const Http& c){
        return (c.path=="/admin/api/bench/start" && c.method=="POST") ||
            (c.path.starts_with("/admin/api/bench/queue/") && c.method=="DELETE") ||
            c.path=="/admin/api/activity" || c.path=="/admin/api/oq/tasks" || c.path.starts_with("/admin/api/oq/cancel/") ||
            (c.path.starts_with("/admin/api/models/") && c.path.ends_with("/abort")) ||
            (c.path.starts_with("/admin/api/bench/") && (c.method=="GET" || c.path.ends_with("/cancel")));
    }
    void read(int listener){
        for(;;){
            int fd=accept(listener,nullptr,nullptr);
            if(fd<0){if(errno==EINTR) continue;return;}
            auto c=make_shared<Http>(fd);
            try{
                try{c->read_request();}
                catch(const invalid_argument& ex){c->error(ex.what(),"400 Bad Request");continue;}
                unique_lock guard(lock);
                auto& queue=priority(*c)?control:work;
                if(queue.size()>=32 || queued_bytes+c->body.size()>64*1024*1024){
                    guard.unlock();
                    c->error("Server queue full","503 Service Unavailable");continue;
                }
                queued_bytes+=c->body.size();
                queue.push_back(std::move(c));
                changed.notify_one();
            }catch(const Disconnected&){}
        }
    }
    shared_ptr<Http> next(bool only_control){
        unique_lock guard(lock);
        if(only_control && control.empty()) return {};
        changed.wait(guard,[&]{return !work.empty() || !control.empty();});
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
