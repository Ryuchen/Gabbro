#pragma once
#include "base.h"
#include <arpa/inet.h>
#include <charconv>
#include <sstream>
#include <map>
#include <curl/curl.h>
#include <sys/socket.h>
#include <signal.h>

inline string dump(J obj){return json_object_to_json_string_ext(obj,JSON_C_TO_STRING_PLAIN);}
inline string json_quote(const string& s){return dump(own(json_object_new_string_len(s.data(),int(s.size()))).get());}
inline void add_json(J array,const string& body){
    auto item=own(json_tokener_parse(body.c_str()));
    json_object_array_add(array,item.release());
}
inline void set_json(J obj,const char* key,const string& body){
    auto item=own(json_tokener_parse(body.c_str()));
    json_object_object_add(obj,key,item.release());
}

struct Disconnected {};
struct Http {
    int fd;
    bool started=false,forwarded=false;
    bool upgrade=false;
    string credential,content_type,ws_key,ws_version;
    string method,path,body,hf_token,cookie,set_cookie;
    map<string,string> params;
    explicit Http(int socket):fd(socket){
        timeval timeout{30,0};
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
    }
    ~Http(){close(fd);}
    void send_all(const string& s){
        size_t pos=0;
        while(pos<s.size()){
            auto n=send(fd,s.data()+pos,s.size()-pos,0);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) throw Disconnected{};
            pos+=n;
        }
    }
    Json parse() const {
        unique_ptr<json_tokener,decltype(&json_tokener_free)> parser(json_tokener_new(),json_tokener_free);
        json_tokener_set_flags(parser.get(),JSON_TOKENER_STRICT|JSON_TOKENER_VALIDATE_UTF8);
        auto root=own(json_tokener_parse_ex(parser.get(),body.data(),int(body.size())));
        if(!json_object_is_type(root.get(),json_type_object)) throw invalid_argument("Expected JSON object");
        return root;
    }
    void read_request(){
        auto read_more=[&](string& buffer){
            char chunk[8192];
            auto n=recv(fd,chunk,sizeof(chunk),0);
            if(n<=0) throw Disconnected{};
            buffer.append(chunk,n);
        };
        string header;
        size_t end;
        while((end=header.find("\r\n\r\n"))==string::npos){
            if(header.size()>16384) throw invalid_argument("Header too large");
            read_more(header);
        }
        body=header.substr(end+4);
        istringstream input(header.substr(0,end));
        string version,line;
        if(!(input>>method>>path>>version) || !version.starts_with("HTTP/1."))
            throw invalid_argument("Expected HTTP/1.x");
        if(auto pos=path.find('?');pos!=string::npos && !path.starts_with("/v1/realtime?")){
            auto decode=[](string value){
                replace(value.begin(),value.end(),'+',' ');
                int n;
                unique_ptr<char,decltype(&curl_free)> decoded(curl_easy_unescape(nullptr,value.c_str(),int(value.size()),&n),curl_free);
                if(!decoded || size_t(n)!=strlen(decoded.get())) throw invalid_argument("Invalid query");
                return string(decoded.get());
            };
            istringstream query(path.substr(pos+1));
            path.resize(pos);
            while(getline(query,line,'&')){
                auto sep=line.find('=');
                if(sep!=string::npos) params[decode(line.substr(0,sep))]=decode(line.substr(sep+1));
            }
        }
        getline(input,line);
        size_t length=0;
        string host,origin;
        bool seen=false;
        while(getline(input,line)){
            if(!line.empty() && line.back()=='\r') line.pop_back();
            auto pos=line.find(':');
            if(pos==string::npos) throw invalid_argument("Invalid header");
            auto key=line.substr(0,pos);
            for(char& c:key) c=tolower((unsigned char)c);
            size_t start=line.find_first_not_of(" \t",pos+1);
            string value=start==string::npos?"":line.substr(start);
            if(key=="authorization" || key=="x-api-key"){
                if(!credential.empty()) throw invalid_argument("Duplicate key");
                if(key=="authorization" && value.starts_with("Bearer ")) credential=value.substr(7);
                else if(key=="x-api-key") credential=value;
            }
            if(key=="x-omlx-forwarded") forwarded=true;
            if(key=="cookie") cookie=value;
            if(key=="x-hf-token") hf_token=value;
            if(key=="upgrade") upgrade=!strcasecmp(value.c_str(),"websocket");
            if(key=="sec-websocket-key") ws_key=value;
            if(key=="sec-websocket-version") ws_version=value;
            if(key=="content-type") content_type=value;
            if(key=="transfer-encoding") throw invalid_argument("Use Content-Length");
            if(key=="origin"){
                if(!origin.empty()) throw invalid_argument("Duplicate Origin");
                origin=value;
            }
            if(key=="host"){
                if(!host.empty()) throw invalid_argument("Duplicate Host");
                host=value;
            }
            if(key=="host" && value.substr(0,value.find(':'))!="127.0.0.1" &&
               value.substr(0,value.find(':'))!="localhost") throw invalid_argument("Local hosts only");
            if(key=="content-length"){
                auto res=from_chars(value.data(),value.data()+value.size(),length);
                if(seen || res.ec!=errc{} || res.ptr!=value.data()+value.size() || length>12582912)
                    throw invalid_argument("Invalid or oversized request");
                seen=true;
            }
        }
        if(!origin.empty()){
            sockaddr_in local{};
            socklen_t len=sizeof(local);
            if(getsockname(fd,(sockaddr*)&local,&len)) throw runtime_error("Socket address unavailable");
            auto port=to_string(ntohs(local.sin_port));
            if((host!="127.0.0.1:"+port && host!="localhost:"+port) || origin!="http://"+host)
                throw invalid_argument("Cross-origin requests are disabled");
        }
        while(body.size()<length) read_more(body);
        body.resize(length);
    }
    void respond(const string& text,string status="200 OK"){
        started=true;
        send_all("HTTP/1.1 "+status+"\r\n"+set_cookie+"Content-Type: application/json; charset=utf-8\r\nConnection: close\r\nContent-Length: "+
                 to_string(text.size())+"\r\n\r\n"+text);
    }
    void binary(const string& data,const string& mime){
        started=true;
        send_all("HTTP/1.1 200 OK\r\nContent-Type: "+mime+
                 "\r\nConnection: close\r\nContent-Length: "+to_string(data.size())+"\r\n\r\n");
        send_all(data);
    }
    void stream(){
        started=true;
        send_all("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    }
    void event(const string& payload){send_all("data: "+payload+"\n\n");}
    void error(const string& message,const string& status){
        auto payload="{\"detail\":"+json_quote(message)+",\"error\":{\"message\":"+json_quote(message)+",\"type\":\""+
            (status.starts_with("5")?"server_error":"invalid_request_error")+"\"}}";
        if(started) event(payload);
        else respond(payload,status);
    }
};
inline int listen_local(int port){
    signal(SIGPIPE,SIG_IGN);
    int fd=socket(AF_INET,SOCK_STREAM,0),one=1;
    sockaddr_in local{};
    local.sin_family=AF_INET;
    local.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    local.sin_port=htons(port);
    setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    if(::bind(fd,(sockaddr*)&local,sizeof(local)) || listen(fd,8))
        throw runtime_error("Cannot listen on 127.0.0.1 port "+to_string(port));
    return fd;
}

inline int integer(J obj,const string& name,int fallback,int lo,int hi){
    auto item=get(obj,name);
    if(!item) return fallback;
    auto n=json_object_get_int64(item);
    if(!json_object_is_type(item,json_type_int) || n<lo || n>hi)
        throw invalid_argument("Invalid "+name);
    return int(n);
}
inline double real_option(J obj,const string& name,double fallback,double lo,double hi){
    auto item=get(obj,name);
    if(!item) return fallback;
    auto n=json_object_get_double(item);
    if((!json_object_is_type(item,json_type_double) && !json_object_is_type(item,json_type_int)) ||
       !isfinite(n) || n<lo || n>hi) throw invalid_argument("Invalid "+name);
    return n;
}
inline bool flag(J obj,const string& name,bool fallback=false){
    auto item=get(obj,name);
    if(!item) return fallback;
    if(!json_object_is_type(item,json_type_boolean)) throw invalid_argument("Invalid "+name);
    return json_object_get_boolean(item);
}
