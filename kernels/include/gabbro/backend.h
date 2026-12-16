#pragma once
#include "views.h"

namespace gbr {
using array=Tensor;
}
inline size_t recommended_memory(){return gbr::get_memory_limit();}
inline void eval_decode(const gbr::Tensors& values){gbr::execute(values,true,true);}
