#pragma once
#include "catalogue.h"

// Native dense Qwen3 uses two 128-dimensional KV tensors per layer (16-bit).
struct Recommendations {
    struct Candidate {
        string name;
        int layers,heads;
        int64_t params=0,bytes=0,downloads=0,context=0;
        string repo() const { return "mlx-community/Qwen3-"+name+"B-4bit"; }
        void load(){
            auto info=Transfer::meta("https://huggingface.co/api/models/"+repo()+"?blobs=true");
            if(text_field(info.get(),"id")!=repo() || text_field(get(info.get(),"config"),"model_type")!="qwen3") return;
            params=Catalogue::number(get(info.get(),"safetensors"),"total");
            downloads=Catalogue::number(info.get(),"downloads");
            auto files=get(info.get(),"siblings");
            if(!json_object_is_type(files,json_type_array)) return;
            for(size_t i=0;i<length(files);i++){
                auto file=element(files,i);
                if(!text_field(file,"rfilename").ends_with(".safetensors")) continue;
                auto size=Catalogue::number(file,"size");
                if(size<=0 || size>(1LL<<40)-bytes) throw runtime_error("Invalid model file size");
                bytes+=size;
            }
        }
        int64_t resident() const {return int64_t(bytes*1.05);}
        string json(const Candidate& lead) const {
            auto row=own(json_tokener_parse(R"({"level":4,"quant_label":"MLX 4-bit","model_type":"qwen3","moe":false,"fp16":false,"vision":false,"audio":false,"mtp":false,"table_on_ssd":false,"table_bytes":0,"model_max_context":40960,"estimated":true})"));
            auto set=[&](string key,J value){json_object_object_add(row.get(),key.c_str(),value);};
            set("repo_id",json_object_new_string(repo().c_str()));
            set("name",json_object_new_string(("Qwen3-"+name+"B").c_str()));
            set("base_name",json_object_new_string(("Qwen3-"+lead.name+"B").c_str()));
            for(auto key:{"total_params","active_params"}) set(key,json_object_new_int64(params));
            set("download_bytes",json_object_new_int64(bytes));
            set("resident_bytes",json_object_new_int64(resident()));
            set("downloads",json_object_new_int64(downloads));
            set("max_context",json_object_new_int64(context));
            double quality=log2(params*0.96/1e9),speed=400e9*0.75/bytes;
            set("smarts",json_object_new_double(quality));
            set("smarts_level",json_object_new_double(clamp(round((quality-1)/0.6)/2,0.5,5.)));
            set("tokens_per_second",json_object_new_double(speed));
            set("speed_level",json_object_new_int(speed>=60?5:speed>=35?4:speed>=18?3:speed>=9?2:1));
            set("relative_speed",json_object_new_double(double(lead.bytes)/bytes));
            return dump(row.get());
        }
    };
    static string list(const fs::path& dir,int64_t metal){
        auto info=own(json_tokener_parse(device_info_json().c_str()));
        if(text_field(info.get(),"chip_name")!="M1" || text_field(info.get(),"chip_variant")!="Max")
            throw invalid_argument("Native recommendations require Apple M1 Max");
        constexpr int64_t gb=1LL<<30;
        int64_t ram=Catalogue::number(info.get(),"memory_gb")*gb;
        if(!ram || metal<=0) throw runtime_error("Device memory limits unavailable");
        auto reserve=clamp<int64_t>(ram*.08,3*gb,8*gb);
        auto aggressive=clamp<int64_t>(ram*.02,gb*3/2,4*gb);
        auto budget=[&](bool high,bool raised){
            auto ceiling=ram-(high?aggressive:reserve);
            auto gpu=raised?max<int64_t>(metal,min<int64_t>(ram*.95,ceiling)):metal;
            ceiling=min(ceiling,gpu);
            auto usable=max<int64_t>(0,ceiling*(high?.97:.92)-gb/2);
            return "{\"tier\":"+json_quote(high?"aggressive":"balanced")+",\"metal_cap_bytes\":"+to_string(gpu)+
                ",\"ceiling_bytes\":"+to_string(ceiling)+",\"usable_bytes\":"+to_string(usable)+"}";
        };
        auto now=budget(false,false),both=budget(true,true);
        auto available=Catalogue::number(own(json_tokener_parse(now.c_str())).get(),"usable_bytes");
        auto suggested=Catalogue::number(own(json_tokener_parse(both.c_str())).get(),"metal_cap_bytes")>>20;
        int wired=0;size_t len=sizeof wired;
        sysctlbyname("iogpu.wired_limit_mb",&wired,&len,nullptr,0);
        auto disk=fs::space(dir).available;
        vector<Candidate> rows={{"32",64,8},{"14",40,8},{"8",36,8},{"4",36,8},{"1.7",28,8},{"0.6",28,8}};
        // Two workers bound simultaneous metadata reads. No model weights are fetched.
        auto load=[&](size_t i){
            for(;i<rows.size();i+=2) try{rows[i].load();}catch(const exception&){rows[i].bytes=0;}
        };
        auto worker=async(launch::async,load,0);
        load(1);worker.get();
        bool found=false;
        string best,faster;
        const Candidate* lead=nullptr;
        int count=0;
        for(auto& row:rows){
            if(row.params<=0 || row.bytes<=0) continue;
            found=true;
            row.context=min<int64_t>(16384,(available-row.resident())/(512*row.layers*row.heads));
            if(row.context<8192 || uint64_t(row.bytes)>disk) continue;
            if(!lead) lead=&row;
            auto& target=count++<3?best:faster;
            if(!target.empty()) target+=",";
            target+=row.json(*lead);
        }
        if(!found) throw runtime_error("Could not retrieve Qwen3 model file metadata");
        return "{\"authors\":[\"mlx-community\"],\"stale\":false,\"device\":{\"chip\":\"Apple M1 Max\",\"bandwidth_gbps\":400,\"prefers_fp16\":true,\"gpu_cores\":"+
            to_string(Catalogue::number(info.get(),"gpu_cores"))+",\"memory_bytes\":"+to_string(ram)+"},\"disk\":{\"model_dir\":"+
            json_quote(dir.string())+",\"free_bytes\":"+to_string(disk)+"},\"memory\":{\"tier\":\"balanced\",\"guard_enabled\":true,\"total_bytes\":"+
            to_string(ram)+",\"reserve_bytes\":"+to_string(reserve)+",\"aggressive_reserve_bytes\":"+to_string(aggressive)+
            ",\"static_ceiling_bytes\":"+to_string(ram-reserve)+",\"wired_limit_set\":"+(wired>0?"true":"false")+
            ",\"binding\":"+json_quote(metal<ram-reserve?"metal":"static")+",\"suggested_wired_limit_mb\":"+to_string(suggested)+
            ",\"scenarios\":{\"now\":"+now+",\"memory_guard\":"+budget(true,false)+",\"wired_limit\":"+budget(false,true)+
            ",\"both\":"+both+"}},\"sections\":{\"best\":["+best+"],\"bigger\":[],\"precise\":[],\"faster\":["+faster+"],\"unlock\":[]}}";
    }
};
