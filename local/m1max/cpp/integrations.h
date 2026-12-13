#pragma once
#include "protocols.h"
#include <curl/curl.h>
#include <map>
#include <set>

struct Remote {
    string body,session;
    long status=0;
    static size_t collect(char* data,size_t n,size_t count,void* context){
        auto& self=*static_cast<Remote*>(context);
        if(n*count>4194304-self.body.size()) return 0;
        self.body.append(data,n*count);
        return n*count;
    }
    static size_t header(char* data,size_t n,size_t count,void* context){
        string line(data,n*count);
        if(!strncasecmp(line.c_str(),"mcp-session-id:",15)){
            auto id=line.substr(15);
            auto first=id.find_first_not_of(" \t");
            if(first==string::npos) return 0;
            id=id.substr(first,id.find_last_not_of(" \r\n\t")-first+1);
            if(id.size()>512 || !all_of(id.begin(),id.end(),[](unsigned char v){return v>=33 && v<127;}))
                return 0;
            static_cast<Remote*>(context)->session=id;
        }
        return n*count;
    }
    Remote(const string& url,const string& data="",const string& session_id=""){
        unique_ptr<CURL,decltype(&curl_easy_cleanup)> handle(curl_easy_init(),curl_easy_cleanup);
        auto h=handle.get();
        if(!h) throw runtime_error("HTTP initialization failed");
        curl_easy_setopt(h,CURLOPT_URL,url.c_str());
        curl_easy_setopt(h,CURLOPT_PROXY,"");
        curl_easy_setopt(h,CURLOPT_NOSIGNAL,1L);
        curl_easy_setopt(h,CURLOPT_CONNECTTIMEOUT,5L);
        curl_easy_setopt(h,CURLOPT_TIMEOUT,20L);
        curl_easy_setopt(h,CURLOPT_WRITEFUNCTION,collect);
        curl_easy_setopt(h,CURLOPT_WRITEDATA,this);
        curl_easy_setopt(h,CURLOPT_HEADERFUNCTION,header);
        curl_easy_setopt(h,CURLOPT_HEADERDATA,this);
        auto headers=curl_slist_append(nullptr,"Accept: application/json, text/event-stream");
        if(!data.empty()){
            headers=curl_slist_append(headers,"Content-Type: application/json");
            headers=curl_slist_append(headers,"MCP-Protocol-Version: 2025-03-26");
            if(!session_id.empty()) headers=curl_slist_append(headers,("Mcp-Session-Id: "+session_id).c_str());
            curl_easy_setopt(h,CURLOPT_POSTFIELDS,data.c_str());
        }
        unique_ptr<curl_slist,decltype(&curl_slist_free_all)> owner(headers,curl_slist_free_all);
        curl_easy_setopt(h,CURLOPT_HTTPHEADER,headers);
        auto result=curl_easy_perform(h);
        curl_easy_getinfo(h,CURLINFO_RESPONSE_CODE,&status);
        if(result!=CURLE_OK || status<200 || status>=300)
            throw runtime_error("Provider failed, HTTP "+to_string(status)+", "+curl_easy_strerror(result));
    }
};

inline string loopback(int port){return "http://127.0.0.1:"+to_string(port);}

struct MCP {
    int port=0,serial=0;
    string session;
    bool initialized=false;
    Json rpc(string method,string params){
        string id=to_string(++serial);
        string data="{\"jsonrpc\":\"2.0\",\"id\":"+id+",\"method\":"+json_quote(method)+",\"params\":"+params+"}";
        Remote result(loopback(port)+"/mcp",data,session);
        if(!result.session.empty()) session=result.session;
        auto& body=result.body;
        if(!body.empty() && body[0]!='{'){
            istringstream stream(body);
            string line;
            while(getline(stream,line)) if(line.starts_with("data:")){
                auto obj=own(json_tokener_parse(line.c_str()+5));
                if(num(obj.get(),"id")==serial){body=line.substr(5);break;}
            }
        }
        auto doc=own(json_tokener_parse(body.c_str()));
        if(num(doc.get(),"id")!=serial || !get(doc.get(),"result")) throw runtime_error("Bad MCP response");
        return own(json_object_get(get(doc.get(),"result")));
    }
    void initialize(){
        if(initialized) return;
        session.clear();
        rpc("initialize",R"({"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"omlx-native","version":"1"}})");
        Remote ack(loopback(port)+"/mcp",R"({"jsonrpc":"2.0","method":"notifications/initialized"})",session);
        initialized=true;
    }
};

struct Integrations {
    map<string,MCP> tools;
    map<string,int> peers;
    set<string> hosts;
    int search=0;
    string key;
    void catalogue(Http& client,bool servers){
        auto items=own(json_object_new_array());
        for(auto& [name,server]:tools){
            server.initialize();
            auto list=server.rpc("tools/list","{}");
            auto entries=get(list.get(),"tools");
            if(servers){
                add_json(items.get(),"{\"name\":"+json_quote(name)+",\"transport\":\"http\",\"state\":\"connected\",\"tools_count\":"+to_string(length(entries))+"}");
                continue;
            }
            for(size_t i=0;i<length(entries);i++){
                auto item=element(entries,i);
                add_json(items.get(),"{\"server\":"+json_quote(name)+",\"name\":"+json_quote(name+"__"+str(get(item,"name")))+
                    ",\"description\":"+(get(item,"description")?dump(get(item,"description")):"\"\"")+
                    ",\"parameters\":"+dump(get(item,"inputSchema"))+"}");
            }
        }
        client.respond(servers?"{\"servers\":"+dump(items.get())+"}":
            "{\"tools\":"+dump(items.get())+",\"count\":"+to_string(length(items.get()))+"}");
    }
    void execute(Http& client,J req){
        auto name=str(get(req,"tool_name"));
        auto pos=name.find("__");
        auto it=tools.find(name.substr(0,pos));
        if(pos==string::npos || it==tools.end()) throw invalid_argument("Unknown MCP server");
        auto args=get(req,"arguments");
        if(args && !json_object_is_type(args,json_type_object)) throw invalid_argument("Expected arguments object");
        it->second.initialize();
        auto result=it->second.rpc("tools/call","{\"name\":"+json_quote(name.substr(pos+2))+
                                   ",\"arguments\":"+(args?dump(args):"{}")+"}");
        client.respond("{\"tool_name\":"+json_quote(name)+",\"content\":"+dump(get(result.get(),"content"))+
                       ",\"is_error\":"+(json_object_get_boolean(get(result.get(),"isError"))?"true":"false")+"}");
    }
    void web(Http& client,J req){
        if(client.path=="/v1/web/search"){
            auto query=str(get(req,"query"));
            if(query.empty() || query.size()>1024) throw invalid_argument("Invalid query");
            if(!search){client.error("No SearXNG provider configured","503 Service Unavailable");return;}
            unique_ptr<char,decltype(&curl_free)> encoded(curl_easy_escape(nullptr,query.data(),int(query.size())),curl_free);
            if(!encoded) throw runtime_error("Query encoding failed");
            Remote r(loopback(search)+"/search?format=json&q="+encoded.get());
            auto root=own(json_tokener_parse(r.body.c_str()));
            J results=get(root.get(),"results");
            auto items=own(json_object_new_array());
            for(size_t i=0;i<min<size_t>(10,length(results));i++){
                J result=element(results,i);
                auto url=str(get(result,"url"));
                if(!url.starts_with("https://") && !url.starts_with("http://")) continue;
                add_json(items.get(),"{\"title\":"+dump(get(result,"title"))+",\"url\":"+json_quote(url)+
                         ",\"snippet\":"+dump(get(result,"content"))+"}");
            }
            client.respond("{\"ok\":true,\"provider\":\"searxng\",\"results\":"+dump(items.get())+"}");
            return;
        }
        auto url=str(get(req,"url"));
        if(!url.starts_with("https://") || url.find_first_of("\r\n\t \\")!=string::npos ||
           url.size()>4096 || url.find('\0')!=string::npos ||
           !hosts.contains(url.substr(8,url.find_first_of("/?#",8)-8)))
            throw invalid_argument("Expected HTTPS URL on a configured host");
        Remote page(url);
        string content;
        bool tag=false;
        for(char ch:page.body){
            if(ch=='<') tag=true;
            else if(ch=='>'){tag=false;content+=" ";}
            else if(!tag) content+=ch;
        }
        if(content.size()>32000){
            size_t end=32000;
            while(end && (content[end]&0xc0)==0x80) --end;
            content.resize(end);
        }
        client.respond("{\"ok\":true,\"url\":"+json_quote(url)+",\"content\":"+json_quote(content)+"}");
    }
};

// Only configured loopback peers receive inference bodies. Never forward credentials.
inline void forward_request(Http& client,int port){
    if(client.forwarded) throw invalid_argument("Routing loop");
    Http peer(socket(AF_INET,SOCK_STREAM,0));
    sockaddr_in local{};
    local.sin_family=AF_INET;
    local.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    local.sin_port=htons(port);
    if(connect(peer.fd,(sockaddr*)&local,sizeof(local))){
        client.error("Worker unavailable","503 Service Unavailable");
        return;
    }
    timeval timeout{180,0};
    setsockopt(peer.fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    peer.send_all("POST "+client.path+" HTTP/1.1\r\nHost: 127.0.0.1:"+to_string(port)+
                  "\r\nContent-Type: application/json\r\nConnection: close\r\nX-OMLX-Forwarded: 1\r\nContent-Length: "+
                  to_string(client.body.size())+"\r\n\r\n"+client.body);
    char chunk[16384];
    while(true){
        auto n=recv(peer.fd,chunk,sizeof(chunk),0);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) break;
        client.started=true;
        client.send_all(string(chunk,n));
    }
    if(!client.started) client.error("Worker did not respond","502 Bad Gateway");
}
