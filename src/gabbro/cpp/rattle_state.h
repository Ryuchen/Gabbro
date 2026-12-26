#pragma once
#include "rattle/entries.h"

namespace rattle {
struct Commit { unsigned offset,accepted,prev,older,checkpoint,ple; bool restore; };
struct Range { unsigned begin,end; };

inline void settle(unsigned end,unsigned width,unsigned keep,unsigned first,const int* input,Commit& plan){
    auto token=[&](unsigned i){return input[i];};
    auto position=[&](unsigned offset,unsigned accepted){plan.offset=offset;plan.accepted=accepted;};
    auto history=[&](unsigned prev,unsigned older){plan.prev=prev;plan.older=older;};
    auto rollback=[&](unsigned checkpoint,unsigned ple){
        plan.checkpoint=checkpoint;
        plan.ple=ple;
        plan.restore=true;
    };
#include "rattle/settle.inc"
}

inline unsigned verify(unsigned width,unsigned consumed,unsigned drawn,const int* input){
    auto token=[&](unsigned i){return input[i];};
#include "rattle/verify.inc"
}

inline unsigned resume(unsigned size,unsigned cached,unsigned draft,Range& range){
    auto draft_range=[&](unsigned begin,unsigned end){range={begin,end};};
#include "rattle/resume.inc"
}

template<class Emit>
inline unsigned delivery(unsigned id,unsigned generated,unsigned limit,Emit& emit){
#include "rattle/delivery.inc"
}
}
