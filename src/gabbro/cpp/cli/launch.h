#pragma once
#include "serve.h"

namespace cli {
struct Tool {
    string name,label,bin,bundle;
    bool installed()const{
        if(!bundle.empty()&&(fs::exists(fs::path("/Applications")/bundle)||fs::exists(home()/"Applications"/bundle)))return true;
        return !bin.empty()&&!which(bin).empty();
    }
};
inline const vector<Tool> tools={
    {"claude","Claude Code","claude",""},{"claude_desktop","Claude Desktop","","Claude.app"},
    {"codex","Codex","codex",""},{"codex_app","Codex App","codex","Codex.app"},
    {"opencode","OpenCode","opencode",""},{"openclaw","OpenClaw","openclaw",""},
    {"hermes","Hermes Agent","hermes",""},{"pi","Pi","pi",""},{"vibe","Mistral Vibe","vibe",""},
    {"copilot","Copilot CLI","copilot",""},{"dsh","DeepSeek Harness","","DeepSeek Harness.app"}
};
inline void environment(string key,string val){if(setenv(key.c_str(),val.c_str(),1))throw runtime_error(strerror(errno));}
inline string quote(const string& s){
    auto j=own(json_object_new_string(s.c_str()));
    return json_object_to_json_string_ext(j.get(),JSON_C_TO_STRING_NOSLASHESCAPE);
}
inline void save_config(const fs::path& path,J root){publish_config(path,pretty(root)+"\n");}
inline J array_item(J list){
    J item=json_object_new_object();
    json_object_array_add(list,item);
    return item;
}
inline J replace_entries(J root,string name,string key){
    auto next=json_object_new_array();
    auto old=get(root,name);
    if(old)for(size_t i=0;i<length(old);i++){
        auto item=element(old,i);
        if(value(item,key)!="gabbro")json_object_array_add(next,json_object_get(item));
    }
    json_object_object_add(root,name.c_str(),next);
    return next;
}
struct Launch {
    const Arguments& args;
    string name,base,url,key,token,model,opus,sonnet,haiku,preferred;
    Strings ids;
    map<string,J> metadata;
    int window=0,limit=0,port=0;
    bool vision=false;
    Json settings=read_object(default_base()/"settings.json"),status=own(json_object_new_object()),catalog=own(json_object_new_object());
    explicit Launch(const Arguments& a):args(a),name(a.subject){
        apply_env(settings.get());
        auto server=get(settings.get(),"server");
        auto hosts=split(a.arg("host",value(server,"host","127.0.0.1")));
        string host=hosts.empty()?"":hosts.front();
        if(host.empty()||host=="::"||host=="0.0.0.0"||flag(get(settings.get(),"tls"),"enabled"))host="127.0.0.1";
        if(host.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_:")!=string::npos)throw invalid_argument("Invalid server hostname");
        port=number(a.arg("port",value(server,"port","8000")));
        if(port<1||port>65535)throw invalid_argument("Invalid server port");
        base="http://"+bracket(host)+":"+to_string(port);
        url=base+"/v1";
        key=a.arg("api-key",value(get(settings.get(),"auth"),"api_key"));
        if(key.empty()&&!a.has("api-key")&&managed_store(default_base())&&(host=="localhost"||host=="127.0.0.1"||host=="::1")){
            auto saved=read_object(default_base()/"state"/to_string(port)/"settings.json");
            key=value(saved.get(),"api_key");
        }
        token=key.empty()?"gabbro":key;
        auto claude=get(settings.get(),"claude_code");
        if(name=="claude_desktop"&&!flag(claude,"desktop_enabled"))
            throw runtime_error("Claude Desktop mode is not enabled in Gabbro settings.\nEnable it in the Gabbro dashboard (Integrations → Claude Desktop) and re-run this command.");
        try{
            Remote health(base+"/health");
            auto doc=own(json_tokener_parse(health.body.c_str()));
            preferred=value(doc.get(),"default_model");
        }catch(const exception&){throw runtime_error("Gabbro server is not running at "+base+"\nStart the server first: gabbro serve");}
        if(name=="claude_desktop")return;
        auto request=[&](string endpoint){
            Strings headers;
            if(!key.empty())headers.push_back("Authorization: Bearer "+key);
            Remote result(url+endpoint,"","",headers);
            return own(json_tokener_parse(result.body.c_str()));
        };
        auto collect=[&](J list){
            if(!list||!json_object_is_type(list,json_type_array))return;
            for(size_t i=0;i<length(list);i++){
                auto info=element(list,i);
                auto id=value(info,"id"),alias=value(info,"model_alias"),kind=value(info,"model_type","llm");
                if(id.empty()||(kind!="llm"&&kind!="vlm"))continue;
                metadata.emplace(id,info);
                if(!alias.empty())metadata.emplace(alias,info);
                auto public_id=alias.empty()?id:alias;
                if(find(ids.begin(),ids.end(),public_id)==ids.end())ids.push_back(public_id);
            }
        };
        try{status=request("/models/status");}catch(const exception& e){cerr<<"Model status unavailable: "<<e.what()<<"\n";}
        collect(get(status.get(),"models"));
        if(ids.empty())collect(get(status.get(),"data"));
        bool automatic=name=="codex"||name=="codex_app"||name=="dsh"||name=="copilot";
        model=a.arg("model");
        if(model.empty()&&automatic)model=value(get(settings.get(),"integrations"),(name=="codex_app"?"codex":name)+"_model");
        if(model.empty())model=a.arg("sonnet",a.arg("opus",a.arg("haiku")));
        if(ids.empty()||(!automatic&&model.empty())){
            try{catalog=request("/models");}catch(const exception& e){if(ids.empty())throw runtime_error("Unable to list models: "+string(e.what()));}
            if(get(catalog.get(),"data")){ids.clear();collect(get(catalog.get(),"data"));}
        }
        if(model.empty()&&!automatic){
            if(ids.empty())throw runtime_error("No models available. Load a model first.");
            if(ids.size()==1){model=ids.front();cout<<"Using model: "<<model<<"\n";}
            else{
                for(size_t i=0;i<ids.size();i++)cout<<i+1<<". "<<ids[i]<<"\n";
                cout<<"Select a model: "<<flush;
                string selection;
                if(!getline(cin,selection))throw runtime_error("Model selection canceled");
                int selected=number(selection);
                if(selected<=0||size_t(selected)>ids.size())throw invalid_argument("Invalid model selection");
                model=ids[selected-1];
            }
        }
        if(automatic){
            if(ids.empty())throw runtime_error("No models available. Load a model first.");
            if(model.empty()&&name!="dsh")model=metadata.contains(preferred)?preferred:ids.front();
            if(!model.empty())model=value(metadata[model],"model_alias").empty()?model:value(metadata[model],"model_alias");
            if(!model.empty()&&find(ids.begin(),ids.end(),model)==ids.end()){
                if(name!="codex"&&name!="codex_app")throw invalid_argument("Model not served: "+model);
                model=find(ids.begin(),ids.end(),preferred)!=ids.end()?preferred:ids.front();
            }
        }
        auto info=metadata[model];
        window=context(model);limit=num(info,"max_tokens");vision=value(info,"model_type")=="vlm";
        if(name=="claude"){
            auto tier=[&](string t){auto id=a.arg(t,value(claude,t+"_model"));return id.empty()?model:id;};
            opus=tier("opus");sonnet=tier("sonnet");haiku=tier("haiku");
            for(auto& id:{model,opus,sonnet,haiku}){
                int n=context(id);
                if(n>0&&n<49152)throw invalid_argument("Claude Code requires at least 48K context for model '"+id+"'");
                if(n>0&&(!window||n<window))window=n;
            }
        }
        if(name=="hermes"&&window>0&&window<64000)throw invalid_argument("Hermes Agent requires at least 64K context");
    }
    int context(const string& id){
        auto info=metadata[id];
        return get(info,"max_context_window")?num(info,"max_context_window"):num(info,"max_model_len");
    }
    void claude(Strings& cmd){
        environment("ANTHROPIC_BASE_URL",base);environment("ANTHROPIC_AUTH_TOKEN",token);environment("ANTHROPIC_API_KEY","");
        environment("CLAUDE_CODE_ATTRIBUTION_HEADER","0");environment("CLAUDE_CODE_AUTO_MODE_SERVER","0");
        environment("API_TIMEOUT_MS","3000000");environment("ANTHROPIC_MODEL",model);
        environment("ANTHROPIC_DEFAULT_OPUS_MODEL",opus);environment("ANTHROPIC_DEFAULT_SONNET_MODEL",sonnet);
        environment("ANTHROPIC_DEFAULT_HAIKU_MODEL",haiku);environment("CLAUDE_CODE_SUBAGENT_MODEL",haiku);
        if(args.has("cross-session")){
            unsetenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC");
            for(auto k:{"DISABLE_AUTOUPDATER","DISABLE_ERROR_REPORTING","DISABLE_FEEDBACK_COMMAND","CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY"})environment(k,"1");
        }else environment("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC","1");
        if(window>0)environment("CLAUDE_CODE_MAX_CONTEXT_TOKENS",to_string(window));
        if(window>=100000&&window<=1000000)environment("CLAUDE_CODE_AUTO_COMPACT_WINDOW",to_string(window));
        auto provided=[&](string key){return any_of(args.extra.begin(),args.extra.end(),[&](auto& v){return v==key||v.starts_with(key+"=");});};
        if(!provided("--disallowedTools")&&!provided("--disallowed-tools"))cmd.insert(cmd.end(),{"--disallowedTools","LSP"});
        if(!provided("--settings"))cmd.insert(cmd.end(),{"--settings",R"({"useAutoModeDuringPlan":false})"});
    }
    void codex(Strings& cmd){
        bool app=name=="codex_app";
        if(app&&fs::is_regular_file("/Applications/Codex.app/Contents/Resources/codex")&&which("codex").empty())
            cmd.front()="/Applications/Codex.app/Contents/Resources/codex";
        auto version=run({cmd.front(),"--version"},5,false);
        smatch match;
        if(regex_search(version,match,regex(R"((\d+)\.(\d+)\.(\d+))"))&&stoi(match[1])==0&&stoi(match[2])<148)
            throw invalid_argument("Codex 0.148 or later is required to read the Gabbro model catalog");
        auto dir=home()/".codex";
        auto file=dir/(string("gabbro-")+(app?"codex-app":"codex")+"-models-"+hash_text(url).substr(0,12)+".json");
        auto root=own(json_tokener_parse(R"({"models":[]})"));
        auto items=get(root.get(),"models");
        int priority=0;
        for(auto& id:ids){
            add_json(items,R"({"description":"Local model served by Gabbro.","visibility":"list","supported_in_api":true,"base_instructions":"You are a coding agent.","shell_type":"shell_command","supported_reasoning_levels":[],"support_verbosity":false,"apply_patch_tool_type":null,"truncation_policy":{"mode":"bytes","limit":10000},"experimental_supported_tools":[],"include_apps_usage_instructions":false})");
            auto item=element(items,priority);
            put(item,"slug",id);put(item,"display_name",id);set_json(item,"priority",to_string(priority++));
            if(int n=context(id);n>0)set_json(item,"context_window",to_string(n));
            set_json(item,"input_modalities",value(metadata[id],"model_type")=="vlm"?"[\"text\",\"image\"]":"[\"text\"]");
            auto levels=get(metadata[id],"reasoning_levels");
            if(levels)for(size_t i=0;i<length(levels);i++){
                auto level=str(element(levels,i));
                if(level=="on"||level=="off")continue;
                auto effort=array_item(get(item,"supported_reasoning_levels"));
                put(effort,"effort",level);put(effort,"description",level+" reasoning effort");
            }
        }
        save_config(file,root.get());
        environment("GABBRO_API_KEY",token);
        if(app){
            auto path=dir/"config.toml";
            if(fs::is_symlink(path)||(fs::exists(path)&&!fs::is_regular_file(path)))throw invalid_argument("Invalid Codex config path");
            ifstream input(path);
            if(fs::exists(path)&&!input)throw runtime_error("Unable to read Codex configuration");
            ostringstream out;
            out<<"model = "<<quote(model)<<"\nmodel_provider = \"gabbro\"\nmodel_catalog_json = "<<quote(file.string())<<"\n";
            bool top=true,skip=false;
            for(string line;getline(input,line);){
                auto text=trim(line);
                if(text.starts_with("[")){top=false;skip=text=="[model_providers.gabbro]";}
                if(skip)continue;
                auto key=trim(text.substr(0,text.find('=')));
                if(top&&(key=="model"||key=="model_provider"||key=="model_catalog_json"))continue;
                out<<line<<"\n";
            }
            out<<"\n[model_providers.gabbro]\nname = \"Gabbro\"\nbase_url = "<<quote(url)<<"\nenv_key = \"GABBRO_API_KEY\"\n";
            publish_config(path,out.str());cmd.push_back("app");
        }else cmd.insert(cmd.end(),{"-c","model_provider=\"gabbro\"","-c","model_providers.gabbro.name=\"Gabbro\"",
            "-c","model_providers.gabbro.base_url="+quote(url),"-c","model_providers.gabbro.env_key=\"GABBRO_API_KEY\"",
            "-c","model_catalog_json="+quote(file.string()),"-m",model});
    }
    void opencode(){
        auto path=home()/".config/opencode/opencode.json";
        auto doc=Desktop::read(path);
        auto provider=section(section(doc.get(),"provider"),"gabbro");
        put(provider,"name","Gabbro");put(provider,"npm","@ai-sdk/openai-compatible");
        set_json(provider,"options","{}");auto options=section(provider,"options");
        put(options,"baseURL",url);if(!key.empty())put(options,"apiKey",key);
        auto entry=section(section(provider,"models"),model);put(entry,"name",model);
        auto modes=section(entry,"modalities");set_json(modes,"input",vision?"[\"text\",\"image\"]":"[\"text\"]");
        set_json(modes,"output","[\"text\"]");
        if(vision)set_json(entry,"attachment","true");
        if(window){auto limits=section(entry,"limit");set_json(limits,"context",to_string(window));set_json(limits,"output",to_string(limit?limit:window));}
        put(doc.get(),"model","gabbro/"+model);
        save_config(path,doc.get());
    }
    void pi_or_openclaw(Strings& cmd){
        bool pi=name=="pi";
        auto dir=pi?home()/".pi/agent":home()/".openclaw";
        auto path=dir/(pi?"models.json":"openclaw.json");
        auto doc=Desktop::read(path);
        auto provider=section(section(pi?doc.get():section(doc.get(),"models"),"providers"),"gabbro");
        put(provider,"baseUrl",url);put(provider,"api","openai-completions");put(provider,"apiKey",token);
        if(pi)set_json(provider,"authHeader","true");
        set_json(provider,"models",R"([{"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0}}])");
        auto entry=element(get(provider,"models"),0);
        put(entry,"id",model);put(entry,"name",model);
        if(!pi)put(entry,"api","openai-completions");
        set_json(entry,"input",vision?"[\"text\",\"image\"]":"[\"text\"]");
        set_json(entry,"reasoning",flag(metadata[model],"enable_thinking")?"true":"false");
        if(window)set_json(entry,"contextWindow",to_string(window));
        if(limit)set_json(entry,"maxTokens",to_string(limit));
        if(pi){
            auto file=dir/"settings.json";auto config=Desktop::read(file);
            put(config.get(),"defaultProvider","gabbro");put(config.get(),"defaultModel",model);
            save_config(file,config.get());
            cmd.insert(cmd.end(),{"--model","gabbro/"+model});
        }else{
            put(section(section(section(doc.get(),"agents"),"defaults"),"model"),"primary","gabbro/"+model);
            put(section(doc.get(),"tools"),"profile",args.arg("tools-profile","coding"));
            cmd.push_back("tui");
        }
        save_config(path,doc.get());
    }
    void hermes(Strings& cmd){
        auto path=home()/".hermes/config.yaml";
        auto doc=yaml_file(path);
        auto provider=doc["providers"]["gabbro"];
        provider["name"]="Gabbro";provider["base_url"]=url;provider["api_key"]=token;
        provider["api_mode"]="chat_completions";provider["default_model"]=model;
        auto entry=doc["model"];entry["provider"]="gabbro";entry["default"]=model;
        for(auto k:{"base_url","api_key","api","api_mode","transport","context_length","max_tokens"})entry.remove(k);
        if(window)entry["context_length"]=window;
        if(limit)entry["max_tokens"]=limit;
        publish_config(path,YAML::Dump(doc)+"\n");
        cmd.insert(cmd.end(),{"chat","--tui","-m",model});
    }
    void vibe(){
        auto alias="gabbro-"+hash_text("["+quote(url)+", "+quote(model)+"]").substr(0,16);
        environment("GABBRO_API_KEY",token);environment("VIBE_ACTIVE_MODEL",alias);
        auto providers=own(json_tokener_parse(R"([{"api_key_env_var":"GABBRO_API_KEY","api_style":"openai","backend":"generic"}])"));
        auto item=element(providers.get(),0);put(item,"name",alias);put(item,"api_base",url);
        environment("VIBE_PROVIDERS",dump(providers.get()));
        auto models=own(json_tokener_parse(R"([{"input_price":0,"output_price":0,"thinking":"off"}])"));
        item=element(models.get(),0);
        put(item,"name",model);put(item,"display_name",model);put(item,"provider",alias);put(item,"alias",alias);
        set_json(item,"supports_images",vision?"true":"false");
        if(window)set_json(item,"max_context_length",to_string(window));
        environment("VIBE_MODELS",dump(models.get()));
    }
    void copilot(Strings& cmd){
        auto path=expand(env("COPILOT_PROVIDERS_CONFIG",env("COPILOT_HOME","~/.copilot")+"/providers.json"));
        auto doc=Desktop::read(path);
        auto provider=array_item(replace_entries(doc.get(),"providers","name"));
        put(provider,"name","gabbro");put(provider,"type","openai");put(provider,"baseUrl",url);
        put(provider,"wireApi","responses");put(provider,"bearerToken",token);
        auto models=replace_entries(doc.get(),"models","provider");
        for(auto& id:ids){
            auto entry=array_item(models);put(entry,"id",id);put(entry,"provider","gabbro");
            int n=context(id);if(n<=0)n=32768;
            set_json(entry,"maxPromptTokens",to_string(n));set_json(entry,"maxContextWindowTokens",to_string(n));
            auto supported=section(section(entry,"capabilities"),"supports");
            set_json(supported,"vision",value(metadata[id],"model_type")=="vlm"?"true":"false");
            if(int max=num(metadata[id],"max_tokens");max>0)set_json(entry,"maxOutputTokens",to_string(max));
        }
        save_config(path,doc.get());
        cmd.insert(cmd.end(),{"--model","gabbro/"+model});
    }
    void dsh(Strings& cmd){
        auto dir=expand(env("GABBRO_DSH_HOME","~/.dsh"));
        auto protocol=env("GABBRO_DSH_API","openai-responses");
        if(protocol!="openai-responses"&&protocol!="openai-completions"&&protocol!="anthropic-messages")throw invalid_argument("Invalid GABBRO_DSH_API");
        for(auto profile:{"desktop","web"}){
            auto path=dir/"profiles"/profile/"cordis.patch.yml";
            if(fs::is_symlink(path))throw invalid_argument("Invalid DSH config path");
            auto doc=fs::exists(path)?YAML::LoadFile(path.string()):YAML::Node(YAML::NodeType::Sequence);
            if(!doc.IsNull()&&!doc.IsSequence())throw invalid_argument("Expected DSH patch list");
            auto entry=[&](string id){
                for(auto item:doc)if(item["id"].as<string>("")==id)return item["config"];
                YAML::Node node;node["id"]=id;node["name"]="@deepseek-ai/dsh-"+id;
                doc.push_back(node);return node["config"];
            };
            auto provider=entry("llm-pi-ai")["providers"]["gabbro"];
            provider["displayName"]="Gabbro";provider["api"]=protocol;provider["baseURL"]=url;provider["apiKeyEnv"]="GABBRO_API_KEY";
            provider["models"]=YAML::Node(YAML::NodeType::Sequence);
            for(auto& id:ids){
                YAML::Node item;item["id"]=id;item["name"]=id;item["input"].push_back("text");
                if(value(metadata[id],"model_type")=="vlm")item["input"].push_back("image");
                if(auto n=context(id))item["contextWindow"]=n;
                if(auto n=num(metadata[id],"max_tokens"))item["maxTokens"]=n;
                provider["models"].push_back(item);
            }
            if(!model.empty()){auto item=entry("agent-default-model");item["provider"]="gabbro";item["model"]=model;}
            publish_config(path,YAML::Dump(doc)+"\n");
        }
        auto path=dir/".credentials.yaml";auto credentials=yaml_file(path);credentials["refs"]["GABBRO_API_KEY"]=token;
        publish_config(path,YAML::Dump(credentials)+"\n");
        for(auto k:{"DSH_HOME","DSH_PROFILE","DSH_PROFILE_DIR"})unsetenv(k);
        cmd={"open","-a","DeepSeek Harness"};
    }
    int start(const Tool& tool){
        if(!tool.installed())throw runtime_error(tool.label+" is not installed.");
        for(auto k:{"PYTHONHOME","PYTHONPATH","VIRTUAL_ENV","__PYVENV_LAUNCHER__"})unsetenv(k);
        Strings cmd={tool.bin};
        if(name=="claude")claude(cmd);
        else if(name=="claude_desktop"){
            Desktop{home()}.configure(true,port,token);
            cmd={"open","-a","Claude"};
        }else if(name=="codex"||name=="codex_app")codex(cmd);
        else if(name=="opencode")opencode();
        else if(name=="pi"||name=="openclaw")pi_or_openclaw(cmd);
        else if(name=="hermes")hermes(cmd);
        else if(name=="vibe")vibe();
        else if(name=="copilot")copilot(cmd);
        else if(name=="dsh")dsh(cmd);
        else throw invalid_argument("Unknown integration");
        cmd.insert(cmd.end(),args.extra.begin(),args.extra.end());
        cout<<"Launching "<<tool.label<<(model.empty()?"":" with model "+model)<<"...\n";
        return execute(cmd);
    }
};
inline int launch(const Arguments& args){
    if(args.subject=="list"){
        cout<<"Available integrations:\n";
        for(auto& tool:tools)cout<<"  "<<left<<setw(12)<<tool.name<<" "<<tool.label<<(tool.installed()?" (installed)":" (not installed)")<<"\n";
        return 0;
    }
    for(auto& tool:tools)if(tool.name==args.subject)return Launch(args).start(tool);
    Strings names;for(auto& tool:tools)names.push_back(tool.name);
    cout<<"Unknown integration: "<<args.subject<<"\nAvailable: "<<join(names)<<"\n";
    return 1;
}
}
