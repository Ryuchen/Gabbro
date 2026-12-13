#include "api.h"

int main(int argc,char** argv){
    try{
        string model,speech,desktop_home;
        bool lazy=false;
        AneMode mode=AneMode::prompt;
        Integrations links;
        int port=18092;
        Sampling options; map<string,string> extra;
        for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--version"){cout<<"oMLX Native "<<native_version<<"\n";return 0;}
            if(key=="--lazy"){lazy=true;continue;}
            if(key=="--native-loop") continue;
            if(key=="--help"){
                cout<<"serve [--version] [--model DIR] [--register ID=DIR] [--ane on|prompt|off] [--lazy] [--speech-model FILE] [--desktop-home DIR] [--key-file FILE] [--peer MODEL=PORT] [--mcp NAME=PORT] [--searxng PORT] [--fetch-host DOMAIN] [--port 18092] [--depth 0..3] [--chunk 32..1024]\n";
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
            else if(key=="--chunk" && n>=32 && n<=1024) options.chunk=n;
            else throw invalid_argument("Invalid option or value "+key);
        }
        if(model.empty()) throw invalid_argument("Expected --model DIR");
        auto listener=listen_local(port);
        if(links.search==port) throw invalid_argument("Search port conflicts with server");
        for(auto& [name,server]:links.tools) if(server.port==port) throw invalid_argument("MCP port conflicts with server");
        for(auto& [name,worker]:links.peers) if(worker==port) throw invalid_argument("Peer port conflicts with server");
        Service service(model,options,extra,mode,lazy,links,filesystem::canonical(argv[0]).parent_path(),port);
        service.maintenance.args=argv;
        service.desktop.home=desktop_home;
        service.speech.path=speech;
        cerr<<"C++/MLX ready at http://127.0.0.1:"<<port<<"/v1\n";
        thread acceptor([&]{service.activity.inbox.read(listener);});
        while(true){
            auto connection=service.activity.inbox.next(false,service.state.expiry(service.models));
            if(!connection){service.models.unload();continue;}
            auto last=service.models.last_used;
            auto& client=*connection;
            service.activity.incoming=connection;
            try{
                try{service.serve(client);}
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
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
