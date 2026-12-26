#pragma once
#include <mlx/mlx.h>
#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/primitives.h>

namespace gbr=mlx::core;
namespace mx=mlx::core;
inline size_t recommended_memory(){
    auto& info=mx::device_info(mx::Device(mx::Device::gpu));
    return info.contains("max_recommended_working_set_size")?
        std::get<size_t>(info.at("max_recommended_working_set_size")):mx::get_memory_limit();
}
inline void eval_decode(const std::vector<gbr::array>& values){gbr::eval(values);}
inline void allocate_activation(gbr::metal::CommandEncoder&,gbr::array& dst){
    dst.set_data(gbr::allocator::malloc(dst.nbytes()));
}
inline bool borrow_activation(gbr::array& dst,const gbr::array& source){
    if(!source.is_donatable()) return false;
    dst.copy_shared_buffer(source);
    return true;
}
