#include "api.h"
#include "cli/serve.h"
#include "cli/lifecycle.h"
#include "cli/smoke.h"
#include "cli/launch.h"

int main(int argc,char** argv){
    try{
        umask(0077);
        string model,speech,desktop_home;
        bool lazy=false;
        AneMode mode=AneMode::prompt;
        Integrations links;
        int port=18092;
        Sampling options; map<string,string> extra;
        cli::Listeners listeners;
        bool legacy=argc>1&&string_view(argv[1])=="--model";
        if(!legacy){
            signal(SIGPIPE,SIG_IGN);
            if(argc==2&&string(argv[1])=="--internal-worker")return cli::worker();
            if(argc==5&&string(argv[1])=="--internal-rank")return cli::rank_main(string(argv[2])=="pipeline_result",cli::number(argv[3]),argv[4]);
            cli::Arguments a;
            a.parse(argc,argv);
            if(a.help||a.cmd.empty()){a.usage();return a.help?0:1;}
            if(a.cmd=="version"){cout<<native_version<<"\n";return 0;}
            if(a.cmd=="cluster"){
                if(a.action=="plan"){
                    try{return cli::plan(a);}
                    catch(const exception& e){cerr<<"Cluster planning failed: "<<e.what()<<"\n";return 2;}
                }
                if(a.action=="status")return cli::cluster_status(a);
                return cli::smoke(a);
            }
            if(a.cmd=="diagnose")return cli::diagnose();
            if(a.cmd=="start"||a.cmd=="stop"||a.cmd=="restart")return cli::lifecycle(a);
            if(a.cmd=="launch"){
                try{return cli::launch(a);}
                catch(const exception& e){cout<<e.what()<<"\n";return 1;}
            }
            lazy=true;
            auto resources=cli::self().parent_path();
            speech=(resources/"models"/"ggml-tiny.bin").string();
            try{listeners.configure(a,links,port,extra);}
            catch(const exception& e){cout<<"Configuration error: "<<e.what()<<"\n";return 1;}
            if(cli::brew_install()||!cli::app_root().empty())desktop_home=cli::home().string();
        }else for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--version"){cout<<"oMLX Native "<<native_version<<"\n";return 0;}
            if(key=="--lazy"){lazy=true;continue;}
            if(key=="--native-loop") continue;
            if(key=="--help"){
                cout<<"serve [--version] [--model DIR] [--register ID=DIR] [--ane on|prompt|off] [--lazy] [--speech-model FILE] [--desktop-home DIR] [--key-file FILE] [--peer MODEL=PORT] [--mcp NAME=PORT] [--searxng PORT] [--fetch-host DOMAIN] [--port 18092] [--depth 0..3] [--chunk 32..8192]\n";
                return 0;
            }
            if(++i==argc) throw invalid_argument("Missing value for "+key);
            if(key=="--desktop-home"){desktop_home=fs::canonical(argv[i]).string();continue;}
            if(key=="--speech-model"){speech=argv[i];continue;}
            if(key=="--model"){model=argv[i];continue;}
            string value=argv[i];
            if(key=="--ane"){
                if(value!="on" && value!="off" && value!="prompt") throw invalid_argument("Invalid ANE mode");
                mode=value=="off"?AneMode::off:value=="prompt"?AneMode::prompt:AneMode::on;
                continue;
            }
            if(key=="--key-file"){
                ifstream in(value);
                if(!getline(in,links.key) || links.key.size()<16 || links.key.size()>1024)
                    throw invalid_argument("Expected API key file with 16 to 1024 characters");
                continue;
            }
            if(key=="--fetch-host"){
                if(value.empty() || value.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-.")!=string::npos)
                    throw invalid_argument("Invalid hostname");
                links.hosts.insert(value);
                continue;
            }
            string name;
            if(key=="--mcp" || key=="--peer"){
                auto pos=value.find('=');
                name=value.substr(0,pos);
                if(pos==string::npos || name.empty() || name.find("__")!=string::npos ||
                   name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=string::npos)
                    throw invalid_argument("Expected NAME=PORT");
                value.erase(0,pos+1);
            }
            if(key=="--register"){
                auto pos=value.find('=');
                if(pos==string::npos || !extra.emplace(value.substr(0,pos),value.substr(pos+1)).second)
                    throw invalid_argument("Expected unique ID=DIR");
                continue;
            }
            int n;

            auto parsed=from_chars(value.data(),value.data()+value.size(),n);
            if(parsed.ec!=errc{} || parsed.ptr!=value.data()+value.size()) throw invalid_argument("Invalid "+key);
            if(key=="--port" && n>=1024 && n<=65535) port=n;
            else if(key=="--searxng" && n>=1024 && n<=65535) links.search=n;
            else if(key=="--mcp" && n>=1024 && n<=65535) links.tools[name].port=n;
            else if(key=="--peer" && n>=1024 && n<=65535) links.peers[name]=n;
            else if(key=="--depth" && n>=0 && n<=3) options.depth=n;
            else if(key=="--chunk" && n>=32 && n<=8192) options.chunk=n;
            else throw invalid_argument("Invalid option or value "+key);
        }
        if(legacy&&model.empty()) throw invalid_argument("Expected --model DIR");
        if(legacy)listeners.sockets.emplace_back(listen_local(port),nullptr);
        if(links.search==port) throw invalid_argument("Search port conflicts with server");
        for(auto& [name,server]:links.tools) if(server.port==port) throw invalid_argument("MCP port conflicts with server");
        for(auto& [name,worker]:links.peers) if(worker==port) throw invalid_argument("Peer port conflicts with server");
        Service service(model,options,extra,mode,lazy,links,cli::self().parent_path(),port);
        service.maintenance.args=argv;
        service.desktop.home=desktop_home;
        service.speech.path=speech;
        if(!legacy)cout<<"Server ready on port "<<port<<endl;
        if(legacy)cerr<<"C++/MLX ready at http://127.0.0.1:"<<port<<"/v1\n";
        for(auto [fd,ctx]:listeners.sockets)thread([&,fd,ctx]{service.activity.inbox.read(fd,ctx);}).detach();
        while(true){
            auto connection=service.activity.inbox.next(false,service.state.expiry(service.models));
            if(!connection){service.models.unload();continue;}
            auto last=service.models.last_used;
            auto& client=*connection;
            service.activity.incoming=connection;
            try{
                try{
                    if(server_options.log=="trace"||server_options.log=="debug"){
                        auto line=client.method+" "+client.path+"\n";
                        cerr<<line;
                        if(server_options.file_logging)ofstream(server_options.log_file,ios::app)<<line;
                    }
                    service.serve(client);
                }
                catch(const Cancelled&){
                    if(client.started){client.event("{\"error\":{\"message\":\"Request aborted\"}}");client.event("[DONE]");}
                    else client.error("Request aborted","409 Conflict");
                }
                catch(const invalid_argument& e){client.error(e.what(),"400 Bad Request");}
                catch(const exception& e){cerr<<e.what()<<endl;client.error("Inference failed","500 Internal Server Error");}
            }catch(const Disconnected&){}
            if(service.models.last_used!=last) service.models.last_used=Clock::now();
            service.activity.incoming.reset();
            service.activity.current.reset();
        }
    }catch(const cli::Usage& e){cerr<<"omlx: error: "<<e.what()<<endl;return 2;}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
