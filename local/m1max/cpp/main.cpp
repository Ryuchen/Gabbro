#include "api.h"

int main(int argc,char** argv){
    try{
        string model;
        int port=18092;
        Sampling options; map<string,string> extra;
        for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--native-loop") continue;
            if(key=="--help"){
                cout<<"serve [--model DIR] [--register ID=DIR] [--port 18092] [--depth 0..3] [--chunk 32..1024]\n";
                return 0;
            }
            if(++i==argc) throw invalid_argument("Missing value for "+key);
            if(key=="--model"){model=argv[i];continue;}
            string value=argv[i];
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
            else if(key=="--depth" && n>=0 && n<=3) options.depth=n;
            else if(key=="--chunk" && n>=32 && n<=1024) options.chunk=n;
            else throw invalid_argument("Invalid option or value "+key);
        }
        if(model.empty()) throw invalid_argument("Expected --model DIR");
        auto listener=listen_local(port);
        Service service(model,options,extra);
        cerr<<"C++/MLX ready at http://127.0.0.1:"<<port<<"/v1\n";
        while(true){
            int fd=accept(listener,nullptr,nullptr);
            if(fd<0){if(errno==EINTR) continue;throw runtime_error("accept failed");}
            Http client(fd);
            try{
                try{service.serve(client);}
                catch(const invalid_argument& e){client.error(e.what(),"400 Bad Request");}
                catch(const exception& e){cerr<<e.what()<<endl;client.error("Inference failed","500 Internal Server Error");}
            }catch(const Disconnected&){}
        }
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
