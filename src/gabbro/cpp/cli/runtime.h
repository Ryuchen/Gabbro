#pragma once
#include <filesystem>
#include <string>
#include <vector>

// The listener threads share this read-only after startup.
struct ServerOptions {
    bool file_logging=false,public_inference=false;
    bool official=false,headless=false,external=false,cache=true,write_through=false;
    std::filesystem::path base,state_root,ssd,log_file;
    std::vector<std::string> dirs;
    std::string log="info",keepalive="off",hf="https://huggingface.co",ms="https://modelscope.cn",ca;
    size_t requests=32,embeddings=1,body=12582912,audio=12582912,image=12582912;
    size_t side=0,guard=0,blocks=8,hot=2ULL<<30,disk=0;
};
inline ServerOptions server_options;
