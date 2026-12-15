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
    exception_ptr failure;
    void fail(exception_ptr error){
        lock_guard guard(lock);
        if(!failure) failure=error;
        changed.notify_one();
    }
    bool enqueue(const shared_ptr<Http>& c){
        const bool urgent=priority(*c);
        lock_guard guard(lock);
        auto& queue=urgent?control:work;
        if(queue.size()>=(urgent?32:server_options.requests) ||
           queued_bytes+c->body.size()>max<size_t>(server_options.body,64*1024*1024)) return false;
        queue.push_back(c);
        queued_bytes+=c->body.size();
        changed.notify_one();
        return true;
    }
    shared_ptr<Http> next(bool only_control,Clock::time_point deadline=Clock::time_point::max()){
        unique_lock guard(lock);
        if(only_control && control.empty()) return {};
        auto ready=[&]{return failure || !work.empty() || !control.empty();};
        if(deadline==Clock::time_point::max()) changed.wait(guard,ready);
        else if(!changed.wait_until(guard,deadline,ready)) return {};
        if(failure) rethrow_exception(failure);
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
