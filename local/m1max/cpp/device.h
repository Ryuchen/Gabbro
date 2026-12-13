#pragma once
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>

inline string device_info_json(){
    char brand[256]{};
    size_t n=sizeof brand;
    if(sysctlbyname("machdep.cpu.brand_string",brand,&n,nullptr,0)) brand[0]=0;
    istringstream words(brand);
    string maker,chip,variant;
    words>>maker>>chip>>variant;
    uint64_t memory=0;
    n=sizeof memory;
    sysctlbyname("hw.memsize",&memory,&n,nullptr,0);
    int cores=0;
    if(auto gpu=IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("IOAccelerator"))){
        if(auto v=IORegistryEntryCreateCFProperty(gpu,CFSTR("gpu-core-count"),kCFAllocatorDefault,0)){
            if(CFGetTypeID(v)==CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v,kCFNumberIntType,&cores);
            CFRelease(v);
        }
        IOObjectRelease(gpu);
    }
    return "{\"chip_name\":"+json_quote(chip)+",\"chip_variant\":"+json_quote(variant)+
        ",\"memory_gb\":"+to_string(memory>>30)+",\"gpu_cores\":"+(cores?to_string(cores):"null")+
        ",\"cpu_cores\":"+to_string(thread::hardware_concurrency())+",\"owner_hash\":null}";
}
