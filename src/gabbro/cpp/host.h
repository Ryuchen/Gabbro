#pragma once
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

struct StudioHost {
    std::string model,chip;
    uint64_t memory;
    int performance,efficiency,gpu;
    bool supported() const {
        return model=="Mac13,1" && chip=="Apple M1 Max" && memory==(64ULL<<30) &&
               performance==8 && efficiency==2 && gpu==24;
    }
    static StudioHost detect(){
        auto text=[](const char* key){
            char value[256]{};
            size_t n=sizeof value;
            return sysctlbyname(key,value,&n,nullptr,0)?std::string{}:std::string(value);
        };
        auto number=[](const char* key,auto value){
            size_t n=sizeof value;
            if(sysctlbyname(key,&value,&n,nullptr,0)) throw std::runtime_error(key);
            return value;
        };
        int cores=0;
        if(auto gpu=IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("AGXAccelerator"))){
            if(auto v=IORegistryEntryCreateCFProperty(gpu,CFSTR("gpu-core-count"),kCFAllocatorDefault,0)){
                if(CFGetTypeID(v)==CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v,kCFNumberIntType,&cores);
                CFRelease(v);
            }
            IOObjectRelease(gpu);
        }
        return {text("hw.model"),text("machdep.cpu.brand_string"),number("hw.memsize",uint64_t{}),
                number("hw.perflevel0.physicalcpu",0),number("hw.perflevel1.physicalcpu",0),cores};
    }
};

inline const StudioHost& studio_host(){
    static const auto host=StudioHost::detect();
    if(!host.supported()) throw std::runtime_error(
        "Gabbro requires Mac Studio Mac13,1, M1 Max, 8P+2E CPU, 24-core GPU and 64 GiB");
    return host;
}

inline void configure_mlx(){
    // MLX reads command buffer limits when it initializes the Metal device.
    if(setenv("MLX_MAX_OPS_PER_BUFFER","64",0) || setenv("MLX_MAX_MB_PER_BUFFER","512",0))
        throw std::runtime_error("Unable to configure MLX command buffers");
    // MLX otherwise chooses the process-wide GDN path from the first
    // prompt length. A short warmup must not change later predictions.
    if(setenv("MLX_GATED_DELTA_CHUNK","16",0))
        throw std::runtime_error("Unable to configure MLX GDN prefill");
}
