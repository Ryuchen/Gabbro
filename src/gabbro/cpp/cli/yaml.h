#pragma once
#include "args.h"
#include <yaml-cpp/yaml.h>

namespace cli {
inline YAML::Node yaml_file(const fs::path& path){
    if(!fs::exists(path))return YAML::Node(YAML::NodeType::Map);
    if(fs::is_symlink(path)||!fs::is_regular_file(path)||fs::file_size(path)>(4<<20))throw invalid_argument("Invalid configuration file");
    auto data=YAML::LoadFile(path.string());
    if(!data.IsMap()&&!data.IsNull())throw invalid_argument("Expected YAML mapping");
    return data;
}
inline void load_mcp(const fs::path& path,Integrations& links){
    if(!fs::is_regular_file(path))throw invalid_argument("Missing MCP configuration");
    auto doc=yaml_file(path);
    auto servers=doc["servers"]?doc["servers"]:doc["mcpServers"];
    if(!servers.IsMap())throw invalid_argument("Expected MCP servers object");
    for(auto item:servers){
        auto name=item.first.as<string>();
        auto spec=item.second;
        if(!spec["enabled"].as<bool>(true)||spec["disabled"].as<bool>(false))continue;
        if(name.empty()||name.find("__")!=string::npos)throw invalid_argument("Invalid MCP name");
        auto& m=links.tools[name];
        if(spec["url"]){
            m.url=spec["url"].as<string>();
            if(!m.url.starts_with("http://")&&!m.url.starts_with("https://"))throw invalid_argument("Invalid MCP endpoint");
            if(spec["headers"])for(auto field:spec["headers"])m.headers.push_back(field.first.as<string>()+": "+field.second.as<string>());
        }else{
            m.command.push_back(spec["command"].as<string>());
            if(spec["args"])for(auto arg:spec["args"])m.command.push_back(arg.as<string>());
            if(spec["env"])for(auto field:spec["env"])m.environment[field.first.as<string>()]=field.second.as<string>();
        }
    }
}
}
