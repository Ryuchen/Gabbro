#pragma once
#include "../http.h"
#include "../version.h"
#include <netdb.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <sys/sysctl.h>
#include <spawn.h>
#include <poll.h>
#include <iomanip>
#include <thread>
#include <set>
#include <numeric>
#include <regex>
#include <mach-o/dyld.h>
#include <crt_externs.h>

namespace cli {
namespace fs=std::filesystem;
using Strings=vector<string>;
inline string env(const string& key,string fallback=""){
    auto v=getenv(key.c_str());
    return v && *v?v:fallback;
}
inline string trim(const string& s){
    auto start=s.find_first_not_of(" \n\t\r");
    return start==string::npos?"":s.substr(start,s.find_last_not_of(" \n\t\r")-start+1);
}
inline Strings split(const string& s,char sep=','){
    istringstream input(s);
    Strings values;
    for(string x;getline(input,x,sep);) if(!trim(x).empty()) values.push_back(trim(x));
    return values;
}
inline string join(const Strings& values,string sep=", "){
    string out;
    for(auto& value:values){if(!out.empty())out+=sep;out+=value;}
    return out;
}
inline string value(J root,const string& name,string fallback=""){
    auto item=get(root,name);
    if(!item)return fallback;
    auto raw=json_object_get_string(item);
    if(!raw)throw invalid_argument("Invalid field: "+name);
    return raw;
}
inline Json read_object(const fs::path& path){
    if(!fs::exists(path))return own(json_object_new_object());
    auto data=own(json_object_from_file(path.c_str()));
    if(!json_object_is_type(data.get(),json_type_object))throw runtime_error("Expected a JSON object in "+path.string());
    return data;
}
inline J section(J root,const string& name){
    if(!get(root,name))set_json(root,name.c_str(),"{}");
    auto result=get(root,name);
    if(!json_object_is_type(result,json_type_object))throw runtime_error("Expected object: "+name);
    return result;
}
inline void put(J root,const string& key,const string& s){
    json_object_object_add(root,key.c_str(),json_object_new_string(s.c_str()));
}
inline string pretty(J root){return json_object_to_json_string_ext(root,JSON_C_TO_STRING_PRETTY|JSON_C_TO_STRING_SPACED|JSON_C_TO_STRING_NOSLASHESCAPE);}
inline fs::path self(){
    uint32_t n=0;_NSGetExecutablePath(nullptr,&n);
    vector<char> path(n);
    if(_NSGetExecutablePath(path.data(),&n))throw runtime_error("Cannot locate executable");
    return fs::canonical(path.data());
}
inline fs::path home(){return env("HOME",".");}
inline fs::path expand(string path){
    if(path.starts_with("~/")||path=="~")path.replace(0,1,home().string());
    return fs::absolute(path).lexically_normal();
}
inline fs::path default_base(){
    auto base=env("OMLX_BASE_PATH");
    if(base.empty()){
        ifstream file(home()/"Library/Application Support/oMLX/base-path");
        getline(file,base);
    }
    return expand(trim(base).empty()?"~/.omlx":trim(base));
}
inline bool managed_store(const fs::path& base){
    auto state=self().parent_path()/"state";
    error_code ec;
    return fs::is_symlink(state,ec)&&fs::equivalent(base/"state",state,ec);
}
inline string which(const string& binary){
    for(auto& dir:split(env("PATH"),':')){
        auto p=fs::path(dir)/binary;
        if(!access(p.c_str(),X_OK)&&fs::is_regular_file(p))return p.string();
    }
    return "";
}
inline vector<char*> pointers(Strings& args){
    vector<char*> out;
    for(auto& arg:args)out.push_back(arg.data());
    out.push_back(nullptr);
    return out;
}
inline int execute(Strings args){
    auto av=pointers(args);
    cout.flush();cerr.flush();
    execvp(av[0],av.data());
    throw runtime_error(args.front()+": "+strerror(errno));
}
inline string run(Strings args,double timeout=5,bool required=true){
    int fd[2];
    if(pipe(fd))throw runtime_error(strerror(errno));
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions,fd[1],1);
    posix_spawn_file_actions_addclose(&actions,fd[1]);
    posix_spawn_file_actions_addclose(&actions,fd[0]);
    auto av=pointers(args);
    pid_t pid;
    int err=posix_spawnp(&pid,av[0],&actions,nullptr,av.data(),*_NSGetEnviron());
    posix_spawn_file_actions_destroy(&actions);
    close(fd[1]);
    if(err){close(fd[0]);if(required)throw runtime_error(strerror(err));return "";}
    auto start=Clock::now();
    string content;
    int status=0;
    fcntl(fd[0],F_SETFL,O_NONBLOCK);
    for(;;){
        char buf[8192];
        ssize_t n=read(fd[0],buf,sizeof buf);
        if(n>0)content.append(buf,n);
        if(n<=0&&waitpid(pid,&status,WNOHANG)==pid)break;
        if(seconds(start)>=timeout||content.size()>16*1024*1024){
            kill(pid,SIGKILL);waitpid(pid,&status,0);close(fd[0]);
            throw runtime_error(args[0]+" exceeded deadline or output limit");
        }
        if(n<=0){pollfd p{fd[0],POLLIN,0};poll(&p,1,20);}
    }
    close(fd[0]);
    if(status&&required)throw runtime_error(args[0]+" failed");
    return trim(content);
}
struct Usage:runtime_error{using runtime_error::runtime_error;};
struct Option{string cmd,key,meta,type,choices,help;};
inline const vector<Option> options={
#include "options.inc"
    {"plan","--model","PATH","str","","Inspect safetensors headers from a downloaded model directory"},
    {"plan","--model-size","SIZE","str","","Plan an estimated model before download (for example 300GB)"},
    {"lifecycle","--timeout","TIMEOUT","float","","Seconds to wait for the macOS app/server to reach the requested state (default: 60)"},
    {"lifecycle","--no-wait","","","","Return after sending the request without waiting for server health"}
};
inline const Strings commands={"start","stop","restart","serve","launch","diagnose","cluster"};
inline const Strings actions={"status","worker-smoke","collective-smoke","pipeline-smoke","plan"};
inline int number(string x){
    int out;
    if(x.starts_with("+"))x.erase(0,1);
    auto end=x.data()+x.size();
    auto r=from_chars(x.data(),end,out);
    if(r.ec!=errc{}||r.ptr!=end)throw Usage("invalid int value: '"+x+"'");
    return out;
}
inline double positive(string s){
    char* end=nullptr;
    auto d=strtod(s.c_str(),&end);
    if(!isfinite(d)||d<=0||end!=s.data()+s.size())throw Usage("must be a finite number greater than 0");
    return d;
}
struct Arguments {
    string cmd,action,subject;
    Strings extra;
    map<string,Strings> params;
    bool help=false;
    bool has(const string& name)const{return params.contains("--"+name);}
    string arg(const string& name,string fallback="")const{
        auto it=params.find("--"+name);return it==params.end()?fallback:it->second.back();
    }
    bool applies(const Option& o)const{
        if(o.cmd=="lifecycle")return cmd=="start"||cmd=="restart"||(cmd=="stop"&&o.key=="--timeout");
        return o.cmd==(cmd=="cluster"?action:cmd);
    }
    void usage()const{
        string name=cmd+(action.empty()?"":" "+action);
        cout<<"usage: omlx"<<(name.empty()?"":" "+name)<<" [-h]";
        if(cmd.empty())cout<<" [--version] {"<<join(commands,",")<<"} ...";
        if(cmd=="cluster"&&action.empty())cout<<" {"<<join(actions,",")<<"} ...";
        if(cmd=="launch")cout<<" tool";
        if(cmd=="diagnose")cout<<" {menubar}";
        cout<<"\n\n";
        if(cmd.empty())cout<<"oMLX - LLM inference, optimized for your Mac\n\n"
            "  start       Start oMLX as a managed background server\n"
            "  stop        Stop the managed background oMLX server\n"
            "  restart     Restart the managed background oMLX server\n"
            "  serve       Start multi-model OpenAI-compatible server\n"
            "  launch      Launch an external tool with oMLX integration\n"
            "  diagnose    Diagnose installation or runtime issues\n"
            "  cluster     Inspect distributed-node readiness and exercise a local worker\n\n";
        if(cmd=="serve")cout<<"Start a multi-model inference server with LRU-based memory management.\n"
            "Models are discovered from subdirectories of --model-dir.\n\n";
        if(cmd=="cluster"&&action.empty())cout<<"Distributed-cluster diagnostics and unequal-memory planning.\n\n"
            "  status             Report local memory, runtime, RDMA, and Thunderbolt readiness\n"
            "  worker-smoke       Exercise a local worker process\n"
            "  collective-smoke   Exercise a two-rank MLX collective on loopback\n"
            "  pipeline-smoke     Run a two-rank Nemotron-H pipeline on loopback\n"
            "  plan               Plan contiguous layers across unequal node memory budgets\n\n";
        if(cmd=="diagnose")cout<<"Run diagnostic checks and print recovery steps.\n  menubar     Check Tahoe ControlCenter visibility\n\n";
        if(cmd=="launch")cout<<"Tool to launch: claude, claude_desktop, copilot, codex, codex_app, opencode, openclaw, hermes, pi, vibe, dsh, or 'list' to show available\n\n";
        cout<<"options:\n  -h, --help    show this help message and exit\n";
        if(cmd.empty())cout<<"  --version     Print the oMLX version and exit\n";
        for(auto& o:options)if(applies(o))cout<<"  "<<o.key<<" "<<o.meta<<"\n      "<<o.help<<"\n";
    }
    void parse(int argc,char** argv){
        if(argc<2)return;
        cmd=argv[1];
        if(cmd=="--help"||cmd=="-h"||cmd=="help"){cmd.clear();help=true;return;}
        if(cmd=="--version"||cmd=="-V"||cmd=="version"){cmd="version";return;}
        if(find(commands.begin(),commands.end(),cmd)==commands.end())throw Usage("argument command: invalid choice: '"+cmd+"'");
        for(int i=2;i<argc;i++){
            string token=argv[i];
            if(token=="--help"||token=="-h"){help=true;return;}
            if(cmd=="launch"&&token=="--"){while(++i<argc)extra.push_back(argv[i]);break;}
            if(!token.starts_with("-")){
                if(cmd=="cluster"&&action.empty()){
                    if(find(actions.begin(),actions.end(),token)==actions.end())throw Usage("invalid cluster action: "+token);
                    action=token;continue;
                }
                if((cmd=="launch"||cmd=="diagnose")&&subject.empty()){subject=token;continue;}
            }
            auto pos=token.find('=');
            auto key=token.substr(0,pos);
            const Option* spec=nullptr;
            for(auto& o:options)if(applies(o)&&key==o.key){spec=&o;break;}
            if(!spec&&key.starts_with("--")&&key.size()>2){
                for(auto& o:options)if(applies(o)&&o.key.starts_with(key)){
                    if(spec)throw Usage("ambiguous option: "+key);
                    spec=&o;
                }
            }
            if(!spec){
                if(cmd=="launch"){extra.push_back(token);continue;}
                throw Usage("unrecognized arguments: "+token);
            }
            key=spec->key;
            string x="true";
            if(spec->meta.empty()){
                if(pos!=string::npos)throw Usage("argument "+key+": ignored explicit argument");
            }else{
                if(pos!=string::npos)x=token.substr(pos+1);
                else{
                    if(++i==argc||string_view(argv[i]).starts_with("--"))throw Usage("argument "+key+": expected one argument");
                    x=argv[i];
                }
                if(spec->type=="int"||spec->type=="_positive_int"){
                    int n=number(x);
                    if(spec->type=="_positive_int"&&n<=0)throw Usage("argument "+key+": must be positive");
                    x=to_string(n);
                }
                if(spec->type=="float"){
                    char* end=nullptr;
                    strtod(x.c_str(),&end);
                    if(x.empty()||end!=x.data()+x.size())throw Usage("argument "+key+": invalid float value");
                }
                if(spec->type=="_positive_float"){
                    try{positive(x);}catch(const Usage& e){throw Usage("argument "+key+": "+e.what());}
                }
                if(!spec->choices.empty()){
                    auto list=split(spec->choices);
                    if(find(list.begin(),list.end(),x)==list.end())throw Usage("argument "+key+": invalid choice: '"+x+"' (choose from "+join(list)+")");
                }
            }
            if(key=="--hf-cache")params.erase("--no-hf-cache");
            if(key=="--no-hf-cache")params.erase("--hf-cache");
            params[key].push_back(x);
        }
        if(cmd=="diagnose"&&subject!="menubar")throw Usage("expected target: menubar");
        if(cmd=="launch"&&subject.empty())throw Usage("the following arguments are required: tool");
        if(cmd=="cluster"&&action.empty())throw Usage("the following arguments are required: cluster_action");
        if(action=="plan"&&has("model")==has("model-size"))throw Usage("provide exactly one of --model and --model-size");
        if(arg("memory-guard")=="off"&&has("memory-guard-gb"))throw Usage("--memory-guard off cannot be combined with --memory-guard-gb (a custom ceiling needs the guard on)");
    }
};
}
