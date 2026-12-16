#pragma once
#include "base.h"

struct MemoryBudget {
    size_t limit,active;
    static MemoryBudget current(){
        static const size_t recommended=recommended_memory();
        size_t limit=min(recommended,gbr::get_memory_limit());
        if(server_options.guard) limit=min(limit,server_options.guard);
        return {limit,gbr::get_active_memory()};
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
        if(gbr::get_cache_memory()>room-min(room,pending)) gbr::clear_cache();
    }
};
