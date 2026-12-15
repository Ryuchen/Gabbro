#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>

class StagedFile {
    std::string path;
    int fd;
public:
    explicit StagedFile(std::string pattern,int suffix=0):path(std::move(pattern)),fd(mkstemps(path.data(),suffix)){
        if(fd<0) throw std::runtime_error("Cannot create temporary file");
    }
    StagedFile(const StagedFile&)=delete;
    ~StagedFile(){
        if(fd>=0) close(fd);
        if(!path.empty()) unlink(path.c_str());
    }
    static std::string media_path(const char* name){
        auto dir=getenv("TMPDIR");
        if(!dir || !*dir) throw std::runtime_error("Media processing requires TMPDIR");
        return (std::filesystem::path(dir)/name).string();
    }
    const std::string& name() const {return path;}
    void write_contents(const std::string& bytes){
        for(size_t pos=0;pos<bytes.size();){
            auto n=write(fd,bytes.data()+pos,bytes.size()-pos);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw std::runtime_error("Cannot write temporary file");
            pos+=size_t(n);
        }
    }
    void finish(){
        int result=close(fd);
        fd=-1;
        if(result) throw std::runtime_error("Cannot close temporary file");
    }
    void publish(const std::filesystem::path& target){
        int result;
        do{result=fsync(fd);}while(result<0 && errno==EINTR);
        finish();
        if(result || rename(path.c_str(),target.c_str()))
            throw std::runtime_error("Cannot persist configuration");
        path.clear();
    }
};

inline void publish_config(const std::filesystem::path& path,const std::string& content){
    auto parent=path.parent_path();
    if(!parent.empty()) std::filesystem::create_directories(parent);
    StagedFile file((parent/".gabbro-config-XXXXXX").string());
    file.write_contents(content);
    file.publish(path);
}
