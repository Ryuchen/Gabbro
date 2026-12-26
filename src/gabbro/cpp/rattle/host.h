#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

namespace rattle {
struct CallbackResult { uint64_t value,error; };
using Dispatch = CallbackResult (*)(void*, unsigned, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) noexcept;
using Entry = unsigned (*)(void*, const unsigned*, Dispatch);

template<class T, std::size_t N>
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
    auto dispatch=[](void* ptr,unsigned op,uint64_t a,uint64_t b,uint64_t c,uint64_t d,uint64_t e,uint64_t f) noexcept -> CallbackResult {
        auto& state=*static_cast<Frame*>(ptr);
        try {
            return {state.call(op,a,b,c,d,e,f),0};
        } catch(...) {
            state.error=std::current_exception();
            return {0,1};
        }
    };
    auto value=entry(&frame,args,dispatch);
    if(frame.error) std::rethrow_exception(frame.error);
    return value;
}
}
