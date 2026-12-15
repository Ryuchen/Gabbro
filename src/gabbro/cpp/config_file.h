#pragma once
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>

// Keep the old file visible until all bytes have reached the staging file.
inline void publish_config(const std::filesystem::path& path,const std::string& content){
    auto parent=path.parent_path();
    if(!parent.empty()) std::filesystem::create_directories(parent);
    auto tmp=(parent/".gabbro-config-XXXXXX").string();
    int fd=mkstemp(tmp.data());
    if(fd<0) throw std::runtime_error("Cannot stage configuration");
    size_t pos=0;
    while(pos<content.size()){
        auto n=write(fd,content.data()+pos,content.size()-pos);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) break;
        pos+=size_t(n);
    }
    int synced;
    do{synced=fsync(fd);}while(synced<0 && errno==EINTR);
    int closed=close(fd);
    if(pos!=content.size() || synced || closed || rename(tmp.c_str(),path.c_str())){
        unlink(tmp.c_str());
        throw std::runtime_error("Cannot persist configuration");
    }
}
