#pragma once
#include "rattle/entries.h"
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <atomic>
#include <bit>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace gbr {
inline MTL::Device* gpu(){
    static auto device=NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if(!device) throw std::runtime_error("Metal device unavailable");
    return device.get();
}

namespace allocator {
struct Pool {
    using Handle=NS::SharedPtr<MTL::Buffer>;
    std::mutex lock;
    std::map<size_t,std::vector<Handle>> bins;
    std::atomic<size_t> active=0,peak=0,cached=0;
    size_t limit=1ULL<<30;

    Handle acquire(size_t bytes){
        std::lock_guard guard(lock);
        Handle buffer;
        auto found=bins.find(bytes);
        bool available=found!=bins.end() && !found->second.empty();
        auto reuse_buffer=[&]{
            buffer=std::move(found->second.back());
            found->second.pop_back();
            cached-=bytes;
        };
        auto new_buffer=[&]{
            buffer=NS::TransferPtr(gpu()->newBuffer(bytes,MTL::ResourceStorageModeShared));
            if(!buffer) throw std::bad_alloc();
        };
        auto activate_buffer=[&]{return active+=bytes;};
        auto peak_bytes=[&]{return peak.load();};
        auto update_peak=[&](size_t n){peak=n;};
#include "rattle/buffer_acquire.inc"
        return buffer;
    }
    void recycle(Handle buffer) noexcept{
        std::lock_guard guard(lock);
        size_t bytes=buffer->length();
        active-=bytes;
        if(!rattle::rattle_buffer_recycle(bytes,cached.load(),limit)) return;
        try{
            bins[bytes].push_back(std::move(buffer));
            cached+=bytes;
        }catch(const std::bad_alloc&){
            // During teardown releasing the allocation needs no cache entry.
        }
    }
};
inline std::shared_ptr<Pool> pool(){
    static auto instance=std::make_shared<Pool>();
    return instance;
}
struct Allocation {
    std::shared_ptr<Pool> owner=pool();
    Pool::Handle handle;
    explicit Allocation(size_t bytes):handle(owner->acquire(bytes)){}
    ~Allocation(){owner->recycle(std::move(handle));}
};
struct Buffer {
    std::shared_ptr<Allocation> allocation;
    MTL::Buffer* metal()const{return allocation->handle.get();}
    void* raw_ptr()const{return metal()->contents();}
    const Buffer& buffer()const{return *this;}
};
inline Buffer malloc(size_t bytes){
    if(bytes>gpu()->maxBufferLength()) throw std::length_error("Tensor exceeds Metal buffer limit");
    auto capacity=rattle::rattle_buffer_capacity(bytes);
    return {std::make_shared<Allocation>(capacity)};
}
}
inline size_t get_active_memory(){return allocator::pool()->active;}
inline size_t get_peak_memory(){return allocator::pool()->peak;}
inline size_t get_cache_memory(){return allocator::pool()->cached;}
inline size_t get_memory_limit(){return gpu()->recommendedMaxWorkingSetSize();}
inline void reset_peak_memory(){
    auto p=allocator::pool();
    std::lock_guard guard(p->lock);
    p->peak=p->active.load();
}
inline void clear_cache(){
    auto p=allocator::pool();
    std::lock_guard guard(p->lock);
    p->bins.clear();
    p->cached=0;
}
inline size_t set_cache_limit(size_t limit){
    auto p=allocator::pool();
    std::lock_guard guard(p->lock);
    size_t previous=p->limit; p->limit=limit;
    if(p->cached>limit){p->bins.clear();p->cached=0;}
    return previous;
}
}
