#pragma once
#include "base.h"

struct MemoryBudget {
    size_t limit,active;
    static MemoryBudget current(){
        static const size_t recommended=[]{
            auto& info=mx::device_info(mx::Device(mx::Device::gpu));
            return info.contains("max_recommended_working_set_size")?
                std::get<size_t>(info.at("max_recommended_working_set_size")):mx::get_memory_limit();
        }();
        size_t limit=min(recommended,mx::get_memory_limit());
        if(server_options.guard) limit=min(limit,server_options.guard);
        return {limit,mx::get_active_memory()};
    }
    size_t remaining() const { return limit-min(limit,active); }
    size_t prefix_limit() const {
        auto requested=server_options.official?server_options.hot:min<size_t>(2ULL<<30,limit/16);
        return min(requested,remaining());
    }
    void check(const char* stage,size_t pending=0) const {
        const size_t room=remaining();
        if((!server_options.official || server_options.guard) && pending>=room)
            throw invalid_argument(string(stage)+" memory guard exceeded");
        if(mx::get_cache_memory()>room-min(room,pending)) mx::clear_cache();
    }
};
