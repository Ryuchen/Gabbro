#include "api.h"
#include <cstdlib>
#include "listeners.h"
#include "cli/serve.h"
#include "cli/launch.h"

int main(int argc,char** argv){
    try{
        studio_host();
        umask(0077);
        string model,desktop_home;
        bool lazy=false;
        AneMode mode=AneMode::prompt;
        Integrations links;
        int port=18092;
        Sampling options; map<string,string> extra;
        cli::Listeners listeners;
        bool legacy=argc>1&&string_view(argv[1])=="--model";
        if(!legacy){
            signal(SIGPIPE,SIG_IGN);
            cli::Arguments a;
            a.parse(argc,argv);
            if(a.help||a.cmd.empty()){a.usage();return a.help?0:1;}
            if(a.cmd=="version"){cout<<native_version<<"\n";return 0;}
            if(a.cmd=="launch"){
                try{return cli::launch(a);}
                catch(const exception& e){cout<<e.what()<<"\n";return 1;}
            }
            lazy=true;
            try{listeners.configure(a,links,port,extra);}
            catch(const exception& e){cout<<"Configuration error: "<<e.what()<<"\n";return 1;}
        }else for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--version"){cout<<"Gabbro "<<native_version<<"\n";return 0;}
            if(key=="--lazy"){lazy=true;continue;}
            if(key=="--native-loop") continue;
            if(key=="--help"){
                cout<<"serve [--version] [--model DIR] [--register ID=DIR] [--ane on|prompt|off] [--lazy] [--desktop-home DIR] [--key-file FILE] [--mcp NAME=PORT] [--searxng PORT] [--fetch-host DOMAIN] [--port 18092] [--depth 0..7] [--chunk 32..8192]\n";
                return 0;
            }
            if(++i==argc) throw invalid_argument("Missing value for "+key);
            if(key=="--desktop-home"){desktop_home=fs::canonical(argv[i]).string();continue;}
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
            if(key=="--mcp"){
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
            else if(key=="--depth" && n>=0 && n<=7) options.depth=n;
            else if(key=="--chunk" && n>=32 && n<=8192) options.chunk=n;
            else throw invalid_argument("Invalid option or value "+key);
        }
        if(legacy&&model.empty()) throw invalid_argument("Expected --model DIR");
        if(legacy)listeners.sockets.emplace_back(listen_local(port),nullptr);
        if(links.search==port) throw invalid_argument("Search port conflicts with server");
        for(auto& [name,server]:links.tools) if(server.port==port) throw invalid_argument("MCP port conflicts with server");
        Service service(model,options,extra,mode,lazy,links,cli::self().parent_path(),port);
        service.maintenance.args=argv;
        service.desktop.home=desktop_home;
        ListenerGroup readers(service.activity.inbox);
        for(auto [fd,ctx]:listeners.sockets) readers.start(fd,ctx);
        if(!legacy)cout<<"Server ready on port "<<port<<endl;
        if(legacy)cerr<<"C++/Metal ready at http://127.0.0.1:"<<port<<"/v1\n";
        auto tick=Clock::now();
        while(true){
            auto expiry=service.state.expiry(service.models);
            auto deadline=expiry;
            const auto& policy=service.defaults;
            if(service.models.current && policy.warm_interval){
                auto last=service.models.last_used;
                auto interval=chrono::duration_cast<Clock::duration>(chrono::duration<double>(policy.warm_interval));
                auto due=max(tick,last)+interval;
                if(due<=last+chrono::seconds(policy.warm_window)) deadline=min(deadline,due);
            }
            auto connection=service.activity.inbox.next(false,deadline);
            if(!connection){
                if(Clock::now()>=expiry) service.models.unload();
                else{
                    const vector<__fp16> zeros(248320);
                    const A idle(zeros.begin(),{1,248320},gbr::float16);
                    gbr::eval(native::top_tokens(idle));
                    tick=Clock::now();
                }
                continue;
            }
            auto last=service.models.last_used;
            exception_ptr failure;
            auto handle=[&](const shared_ptr<Http>& connection,Inference* job){
                auto& client=*connection;
                service.activity.incoming=connection;
                try{
                    try{
                        if(job){
                            if(failure && job->task.promise().prompt) rethrow_exception(failure);
                            job->task.resume();
                            job->check();
                        }else{
                            if(server_options.log=="trace"||server_options.log=="debug"){
                                auto line=client.method+" "+client.path+"\n";
                                cerr<<line;
                                if(server_options.file_logging)ofstream(server_options.log_file,ios::app)<<line;
                            }
                            service.serve(client);
                        }
                    }
                    catch(const Cancelled&){
                        if(client.started){client.event("{\"error\":{\"message\":\"Request aborted\"}}");client.event("[DONE]");}
                        else client.error("Request aborted","409 Conflict");
                    }
                    catch(const invalid_argument& e){client.error(e.what(),"400 Bad Request");}
                    catch(const exception& e){cerr<<e.what()<<endl;client.error("Inference failed","500 Internal Server Error");}
                }catch(const Disconnected&){}
                service.activity.incoming.reset();
                service.activity.current.reset();
            };
            handle(connection,nullptr);
            auto& pending=service.pending;
            while(!pending.empty() && pending.size()<4 && pending.back().second.task.promise().prompt){
                auto next=service.activity.inbox.take_completion();
                if(!next) break;
                auto count=pending.size();
                handle(next,nullptr);
                if(pending.size()==count) break;
            }
            vector<PackedPrompt*> group;
            for(auto& item:pending)
                if(auto row=item.second.task.promise().prompt) group.push_back(row);
            if(group.size()>1){
                try{PackedPrompt::run(service.models.current->weights,std::move(group),[&]{service.activity.pump();});}
                catch(...){failure=current_exception();}
            }
            for(auto& [client,job]:pending) handle(client,&job);
            pending.clear();
            if(service.models.last_used!=last) service.models.last_used=Clock::now();
        }
    }catch(const cli::Usage& e){cerr<<"gabbro: error: "<<e.what()<<endl;return 2;}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
