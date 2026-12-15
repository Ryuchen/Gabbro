#pragma once
#include "host.h"

inline string device_info_json(){
    const auto& host=studio_host();
    return "{\"chip_name\":\"M1\",\"chip_variant\":\"Max\",\"memory_gb\":"+to_string(host.memory>>30)+
        ",\"gpu_cores\":"+to_string(host.gpu)+",\"cpu_cores\":"+to_string(host.performance+host.efficiency)+
        ",\"owner_hash\":null}";
}
