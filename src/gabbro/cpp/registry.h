#pragma once
#include "version.h"
#include "decode.h"
#include "tokenizer.h"
#include <map>
#include <libproc.h>

struct Engine {
    Tokenizer tokenizer;
    Weights weights;
    unique_ptr<FlashWeights> flash;
    Prefix prefix;
    unique_ptr<DraftProjection> projection;
    NS::SharedPtr<MTL::ResidencySet> residency;
    Engine(Tokenizer&& prepared,const string& path,AneMode mode,const string& adapter):
        tokenizer(std::move(prepared)),weights(path){
        weights.apply_adapter(adapter);
        prefix.configure(path,adapter,40,int(mode));
        if(mode!=AneMode::off) projection=make_unique<DraftProjection>(weights,mode);
        MemoryBudget::current().check("Model load");
        auto pool=NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto descriptor=NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
        NS::Error* error=nullptr;
        residency=NS::TransferPtr(gbr::gpu()->newResidencySet(descriptor.get(),&error));
        if(!residency) throw runtime_error(error->localizedDescription()->utf8String());
        for(auto& [name,t]:weights.arrays) residency->addAllocation(t.buffer().metal());
        for(auto& [name,t]:weights.prepared) residency->addAllocation(t.buffer().metal());
        residency->commit();
        gbr::metal::get_command_encoder({}).command_queue()->addResidencySet(residency.get());
    }
    ~Engine(){
        gbr::metal::get_command_encoder({}).command_queue()->removeResidencySet(residency.get());
    }
    void prepare_draft(Sampling& options){
        options.cost_aware=options.strategy=="cost";
        if(!options.dflash && !options.dmtp){
            flash.reset();
            return;
        }
        if(!options.depth) throw invalid_argument("DFlash2 needs a positive verification depth");
        if(!flash || flash->dmtp!=options.dmtp){
            auto path=options.draft_directory/(options.dmtp?"dmtp":"dflash2")/"model.safetensors";
            flash=make_unique<FlashWeights>(path.string(),options.dmtp);
        }
        options.flash_weights=flash.get();
    }
    AneUsage usage() const {return projection?projection->usage:AneUsage{};}
};
struct ModelIndex {
    map<string,string> paths,adapters,available_adapters,aliases;
    string primary;
    void discover(const filesystem::path& directory){
        if(!filesystem::is_directory(directory)) return;
        for(auto& entry:filesystem::directory_iterator(directory)){
            auto id=entry.path().filename().string();
            if(entry.is_symlink() || !entry.is_directory() || id.starts_with(".") ||
               id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=string::npos) continue;
            if(filesystem::is_regular_file(entry.path()/"adapter_config.json")){
                available_adapters.emplace(id,entry.path().string());
                continue;
            }
            if(Weights::available(entry.path())){
                paths.emplace(id,entry.path().string());
                if(primary.empty()) primary=id;
            }
        }
    }
};

struct Registry : ModelIndex {
    string active;
    map<string,string> registered;
    string startup;
    Clock::time_point last_used=Clock::now();
    unique_ptr<Engine> current;
    int64_t requests=0,generated=0;
    AneMode mode;
    explicit Registry(const string& primary_path,const map<string,string>& extra,AneMode mode,bool lazy):mode(mode){
        paths=extra;
        primary=filesystem::path(primary_path).lexically_normal().filename().string();
        if(primary.empty()) primary=filesystem::path(primary_path).parent_path().filename().string();
        if(lazy && !filesystem::is_regular_file(primary_path+"/config.json")) primary.clear();
        else if(!paths.emplace(primary,primary_path).second) throw invalid_argument("Duplicate model ID");
        for(auto& [id,path]:paths){
            if(id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=string::npos ||
               !filesystem::is_regular_file(path+"/config.json"))
                throw invalid_argument("Invalid registered model "+id);
            if(!Weights::available(path)) throw invalid_argument(Weights::requirement);
        }
        if(primary.empty() && !paths.empty()) primary=paths.begin()->first;
        registered=paths;startup=primary;

    }
    void install(ModelIndex next){
        if(current && (!next.paths.contains(active) || next.paths.at(active)!=paths.at(active))) unload();
        static_cast<ModelIndex&>(*this)=std::move(next);
    }
    void unload(){
        if(!current) return;
        current.reset();
        active.clear();
        gbr::clear_cache();
    }
    Engine& load(const string& id){
        auto it=paths.find(id);
        if(it==paths.end()) throw invalid_argument("Model not registered");
        if(active!=id){
            Tokenizer prepared(it->second);
            unload();
            try{
                current=make_unique<Engine>(std::move(prepared),it->second,mode,adapters[id]);
                active=id;
            }catch(...){
                current.reset();
                gbr::clear_cache();
                throw;
            }
        }
        last_used=Clock::now();
        return *current;
    }
    int context_limit(const string& name) const {
        auto id=aliases.contains(name)?aliases.at(name):name;
        if(current && active==id) return current->weights.context;
        if(!paths.contains(id)) return 16384;
        auto config=own(json_object_from_file((paths.at(id)+"/config.json").c_str()));
        return Weights::context_limit(config.get());
    }
    string describe(const string& id) const {
        return "{\"id\":"+json_quote(id)+",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\",\"loaded\":"+
            ((id==active || (aliases.contains(id) && aliases.at(id)==active))?"true":"false")+",\"max_model_len\":"+to_string(context_limit(id))+"}";
    }
    string list() const {
        string data;
        for(auto& [id,path]:paths) data+=(data.empty()?"":",")+describe(id);
        for(auto& [id,source]:aliases) data+=(data.empty()?"":",")+describe(id);
        return "{\"object\":\"list\",\"data\":["+data+"]}";
    }
    bool route(Http& client){
        auto path=client.path;
        if(client.method=="GET"){
            if(path=="/health" || path=="/api/status"){
                rusage_info_v6 usage{};
                auto budget=MemoryBudget::current();
                bool measured=proc_pid_rusage(getpid(),RUSAGE_INFO_V6,(rusage_info_t*)&usage)==0;
                client.respond(string("{\"status\":\"ok\",\"runtime\":\"C++/Metal\",\"version\":")+json_quote(native_version)+",\"ready\":"+
                    (current?"true":"false")+",\"active_model\":"+json_quote(active)+
                    ",\"requests\":"+to_string(requests)+",\"generated_tokens\":"+to_string(generated)+
                    ",\"ane_enabled\":"+(current && current->projection?"true":"false")+
                    ",\"ane_mode\":"+json_quote(mode==AneMode::off?"off":mode==AneMode::prompt?"prompt":"on")+
                    ",\"ane_fw_tiles\":"+(current && current->projection && ane::ane_fw_events_available()?"true":"false")+
                    ",\"ane_relative_l2\":"+(current && current->projection?to_string(current->projection->relative_error):"null")+
                    ","+(current?current->usage():AneUsage{}).fields({})+
                    ",\"ple_resident_bytes\":"+to_string(current?current->weights.hot.capacity()*sizeof(Weights::HotRow):0)+
                    ",\"memory_budget_bytes\":"+to_string(budget.limit)+
                    ",\"memory_headroom_bytes\":"+to_string(budget.remaining())+
                    ",\"prefix_logical_bytes\":"+to_string(current?current->prefix.bytes:0)+
                    ",\"mlx_bytes\":"+to_string(budget.active)+
                    ",\"mlx_cache_bytes\":"+to_string(gbr::get_cache_memory())+
                    ",\"footprint_bytes\":"+(measured?to_string(usage.ri_phys_footprint):"null")+
                    ",\"cached_tokens\":"+to_string(current?current->prefix.latest():0)+"}");
                return true;
            }
            if(path=="/v1/models" || path=="/v1/models/status"){
                if(server_options.official&&path=="/v1/models/status"){
                    auto doc=own(json_tokener_parse(list().c_str()));
                    auto items=get(doc.get(),"data");
                    for(size_t i=0;i<length(items);i++){
                        auto item=element(items,i);
                        set_json(item,"model_type","\"llm\"");
                        set_json(item,"max_context_window",to_string(num(item,"max_model_len")));
                    }
                    client.respond("{\"models\":"+dump(items)+"}");return true;
                }
                client.respond(list());return true;
            }
        }
        if(path=="/api/ane" && client.method=="POST"){
            auto doc=client.parse();
            J value=get(doc.get(),"enabled");
            if(json_object_is_type(value,json_type_boolean)==0) throw invalid_argument("Expected enabled boolean");
            auto prompt=get(doc.get(),"prompt_only");
            if(prompt && !json_object_is_type(prompt,json_type_boolean)) throw invalid_argument("Invalid prompt_only");
            auto requested=!json_object_get_boolean(value)?AneMode::off:
                           json_object_get_boolean(prompt)?AneMode::prompt:AneMode::on;
            if(current && mode!=requested){
                if(requested==AneMode::off) current->projection.reset();
                else if(current->projection) current->projection->prompt_only=requested==AneMode::prompt;
                else current->projection=make_unique<DraftProjection>(current->weights,requested);
                current->prefix=Prefix{};
                current->prefix.configure(paths.at(active),adapters[active],40,int(requested));
            }
            mode=requested;
            client.respond(mode!=AneMode::off?"{\"enabled\":true}":"{\"enabled\":false}");
            return true;
        }
        if((path=="/api/cache" && client.method=="DELETE") ||
           (path=="/admin/api/hot-cache/clear" && client.method=="POST")){
            if(current){
                current->prefix.clear_hot();
                fill(current->weights.hot.begin(),current->weights.hot.end(),Weights::HotRow{});
            }
            gbr::clear_cache();
            client.respond("{\"cleared\":true}");return true;
        }
        if(!path.starts_with("/v1/models/")) return false;
        string name=path.substr(11);
        auto pos=name.find('/');
        string id=name.substr(0,pos);
        if(aliases.contains(id) && pos==string::npos && client.method=="GET"){client.respond(describe(id));return true;}
        if(!paths.contains(id)){client.error("Unknown model","404 Not Found");return true;}
        if(pos==string::npos && client.method=="GET") client.respond(describe(id));
        else if(pos!=string::npos && client.method=="POST"){
            auto op=name.substr(pos+1);
            if(op=="load") load(id);
            else if(op=="unload"){if(id==active) unload();}
            else throw invalid_argument("Unknown model operation");
            client.respond(describe(id));
        }else client.error("Unknown model operation","404 Not Found");
        return true;
    }
};
