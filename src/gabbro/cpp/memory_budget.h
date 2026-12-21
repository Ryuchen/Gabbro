#pragma once
#include "base.h"
#include "rattle/entries.h"

struct MemoryBudget {
    size_t limit,active;
    static MemoryBudget current(){
        static const size_t recommended=recommended_memory();
        auto limit=rattle::rattle_memory_limit(recommended,gbr::get_memory_limit(),server_options.guard);
        return {limit,gbr::get_active_memory()};
    }
    size_t remaining() const {return rattle::rattle_memory_room(limit,active);}
    size_t prefix_limit() const {
        return rattle::rattle_prefix_budget(limit,remaining(),server_options.official,server_options.hot);
    }
    void check(const char* stage,size_t pending=0) const {
        bool guarded=!server_options.official || server_options.guard;
        auto action=rattle::rattle_memory_check(remaining(),pending,guarded,gbr::get_cache_memory());
        if(action==2) throw invalid_argument(string(stage)+" memory guard exceeded");
        if(action==1) gbr::clear_cache();
    }
};
