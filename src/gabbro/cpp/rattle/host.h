#pragma once
#include <array>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

namespace rattle {
using Dispatch = uint64_t (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned) noexcept;
using Entry = unsigned (*)(void*, const unsigned*, Dispatch);

template<class T, size_t N>
class Slots {
    std::array<std::optional<T>,N> values;
public:
    unsigned put(unsigned slot,T value){
        values.at(slot).emplace(std::move(value));
        return slot;
    }
    T& get(unsigned slot){return values.at(slot).value();}
};

template<class F>
unsigned run(Entry entry,const unsigned* args,F callback){
    struct Frame {
        F& call;
        std::exception_ptr error;
    } frame{callback,{}};
    auto dispatch=[](void* ptr,unsigned op,unsigned a,unsigned b,unsigned c,unsigned d,unsigned e,unsigned f) noexcept -> uint64_t {
        auto& state=*static_cast<Frame*>(ptr);
        try {
            return state.call(op,a,b,c,d,e,f);
        } catch(...) {
            state.error=std::current_exception();
            return uint64_t{1}<<32;
        }
    };
    auto value=entry(&frame,args,dispatch);
    if(frame.error) std::rethrow_exception(frame.error);
    return value;
}
}
