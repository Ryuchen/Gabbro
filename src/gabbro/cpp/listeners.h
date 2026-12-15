#pragma once
#include "queue.h"
#include <array>
#include <poll.h>
#include <thread>

// One reader per listening socket. Only the service thread touches model state.
class ListenerGroup {
    Inbox& inbox;
    int wake[2];
    vector<thread> readers;
    struct Pending {
        shared_ptr<Http> client;
        Clock::time_point deadline;
    };
    static constexpr size_t capacity=64;
    static constexpr auto idle=chrono::seconds(5);

    void read(int listener,SSL_CTX* ctx){
        deque<Pending> pending;
        array<pollfd,capacity+2> fds{};
        fds[0]={wake[0],POLLIN,0};
        fds[1]={listener,POLLIN,0};
        for(;;){
            auto now=Clock::now();
            while(!pending.empty() && pending.front().deadline<=now) pending.pop_front();
            int timeout=pending.empty()?-1:int(chrono::ceil<chrono::milliseconds>(pending.front().deadline-now).count());
            for(size_t i=0;i<pending.size();++i) fds[i+2]={pending[i].client->fd,POLLIN,0};
            int n=poll(fds.data(),pending.size()+2,timeout);
            if(n<0){
                if(errno==EINTR) continue;
                throw system_error(errno,generic_category(),"listener poll");
            }
            if(fds[0].revents) return;
            if(!n) continue;
            if(fds[1].revents&(POLLERR|POLLNVAL|POLLHUP)) throw runtime_error("Listener unavailable");
            auto end=fds.begin()+2+pending.size();
            auto ready=find_if(fds.begin()+2,end,[](auto& socket){return socket.revents;});
            if(ready!=end){
                auto it=pending.begin()+(ready-(fds.begin()+2));
                auto client=std::move(it->client);
                pending.erase(it);
                try{
                    try{client->secure(ctx);client->read_request();}
                    catch(const invalid_argument& ex){client->error(ex.what(),"400 Bad Request");continue;}
                    if(!inbox.enqueue(client)) client->error("Server queue full","503 Service Unavailable");
                }catch(const Disconnected&){}
                continue;
            }
            if(!(fds[1].revents&POLLIN)) continue;
            int fd=accept(listener,nullptr,nullptr);
            if(fd<0){
                if(errno==EINTR || errno==ECONNABORTED || errno==EAGAIN) continue;
                if(errno==EMFILE || errno==ENFILE || errno==ENOBUFS || errno==ENOMEM){
                    if(!pending.empty()) pending.pop_front();
                    poll(fds.data(),1,100);
                    continue;
                }
                throw system_error(errno,generic_category(),"accept");
            }
            if(pending.size()==capacity) pending.pop_front();
            pending.push_back({make_shared<Http>(fd),Clock::now()+idle});
        }
    }
public:
    explicit ListenerGroup(Inbox& inbox):inbox(inbox){
        if(pipe(wake)) throw system_error(errno,generic_category(),"listener wake pipe");
    }
    void start(int fd,SSL_CTX* ctx){
        readers.emplace_back([this,fd,ctx]{
            try{read(fd,ctx);}
            catch(...){inbox.fail(current_exception());}
        });
    }
    ~ListenerGroup(){
        close(wake[1]);
        for(auto& reader:readers) reader.join();
        close(wake[0]);
    }
};
