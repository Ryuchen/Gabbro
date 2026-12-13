#pragma once
#include "tools.h"
#include <deque>
#include <map>

struct StoredResponses {
    struct Entry {string id,model,body,history;};
    deque<Entry> entries;
    const Entry* find(const string& id) const {
        for(auto& entry:entries) if(entry.id==id) return &entry;
        return nullptr;
    }
    void put(Entry entry){
        entries.push_back(std::move(entry));
        size_t bytes=0;
        for(auto& item:entries) bytes+=item.history.size()+item.body.size();
        while(entries.size()>32 || bytes>32*1024*1024){
            bytes-=entries.front().history.size()+entries.front().body.size();
            entries.pop_front();
        }
    }
    bool route(Http& c){
        string prefix="/v1/responses/";
        if(!c.path.starts_with(prefix)) return false;
        string id=c.path.substr(prefix.size());
        for(auto i=entries.begin();i!=entries.end();++i){
            if(i->id!=id) continue;
            if(c.method=="GET") c.respond(i->body);
            else if(c.method=="DELETE"){
                entries.erase(i);
                c.respond("{\"id\":"+json_quote(id)+",\"object\":\"response.deleted\",\"deleted\":true}");
            }else c.error("Unsupported method","405 Method Not Allowed");
            return true;
        }
        c.error("Response not found","404 Not Found");
        return true;
    }
};

inline void add_json(J array,const string& body){
    auto item=own(json_tokener_parse(body.c_str()));
    json_object_array_add(array,item.release());
}
inline void set_json(J obj,const char* key,const string& body){
    auto item=own(json_tokener_parse(body.c_str()));
    json_object_object_add(obj,key,item.release());
}

struct Protocol {
    Http& client;
    StoredResponses& store;
    bool responses,messages,count,stream=false,started_text=false;
    string id,model,base;
    int sequence=0;
    explicit Protocol(Http& c,StoredResponses& s):client(c),store(s),
        responses(c.path=="/v1/responses"),messages(c.path=="/v1/messages" || c.path=="/v1/messages/count_tokens"),
        count(c.path=="/v1/messages/count_tokens"){}
    bool alternate() const {return responses || messages;}

    void append_message(J out,J message){
        if(get(message,"type")){
            string type=str(get(message,"type"));
            if(type=="function_call_output"){
                add_json(out,"{\"role\":\"tool\",\"content\":"+dump(get(message,"output"))+"}");
                return;
            }
            if(type=="function_call"){
                FunctionCall call{str(get(message,"call_id")),str(get(message,"name")),str(get(message,"arguments"))};
                add_json(out,"{\"role\":\"assistant\",\"tool_calls\":["+call.openai()+"]}");
                return;
            }
        }
        string role=str(get(message,"role"));
        if(role=="developer") role="system";
        J content=get(message,"content");
        if(!json_object_is_type(content,json_type_array)){
            json_object_array_add(out,json_object_get(message));
            if(role=="system") set_json(message,"role","\"system\"");
            return;
        }
        auto parts=own(json_object_new_array());
        vector<FunctionCall> calls;
        for(size_t j=0;j<length(content);j++){
            auto part=element(content,j);
            auto type=str(get(part,"type"));
            if(type=="text" || type=="input_text" || type=="output_text")
                add_json(parts.get(),"{\"type\":\"text\",\"text\":"+dump(get(part,"text"))+"}");
            else if(type=="input_image" || type=="image_url")
                add_json(parts.get(),"{\"type\":\"image_url\",\"image_url\":"+dump(get(part,"image_url"))+"}");
            else if(type=="image"){
                auto source=get(part,"source");
                string url="data:"+str(get(source,"media_type"))+";base64,"+str(get(source,"data"));
                add_json(parts.get(),"{\"type\":\"image_url\",\"image_url\":"+json_quote(url)+"}");
            }else if(type=="tool_use")
                calls.push_back({str(get(part,"id")),str(get(part,"name")),dump(get(part,"input"))});
            else if(type=="tool_result")
                add_json(out,"{\"role\":\"tool\",\"content\":"+dump(get(part,"content"))+"}");
            else throw invalid_argument("Unsupported message block");
        }
        if(length(parts.get()) || !calls.empty()){
            string msg="{\"role\":"+json_quote(role)+",\"content\":"+dump(parts.get());
            if(!calls.empty()) msg+=",\"tool_calls\":"+call_list(calls);
            add_json(out,msg+"}");
        }
    }
    void prepare(J req,const string& name){
        model=name;
        stream=flag(req,"stream");
        auto history=own(json_object_new_array());
        auto system=get(req,responses?"instructions":"system");
        if(system) add_json(history.get(),"{\"role\":\"system\",\"content\":"+dump(system)+"}");
        if(responses && get(req,"previous_response_id")){
            auto previous=store.find(str(get(req,"previous_response_id")));
            if(!previous || previous->model!=model) throw invalid_argument("Previous response not available");
            auto past=own(json_tokener_parse(previous->history.c_str()));
            for(size_t i=0;i<length(past.get());i++)
                json_object_array_add(history.get(),json_object_get(element(past.get(),i)));
        }
        J input=get(req,responses?"input":"messages");
        if(responses && json_object_is_type(input,json_type_string))
            add_json(history.get(),"{\"role\":\"user\",\"content\":"+dump(input)+"}");
        else for(size_t i=0;i<length(input);i++) append_message(history.get(),element(input,i));
        json_object_object_add(req,"messages",history.release());
        if(get(req,"max_output_tokens")) set_json(req,"max_tokens",dump(get(req,"max_output_tokens")));
        if(get(req,"stop_sequences")) set_json(req,"stop",dump(get(req,"stop_sequences")));
        if(auto tools=get(req,"tools")){
            auto normalized=own(json_object_new_array());
            for(size_t i=0;i<length(tools);i++){
                auto tool=element(tools,i);
                if(get(tool,"function")){json_object_array_add(normalized.get(),json_object_get(tool));continue;}
                if(get(tool,"input_schema")) set_json(tool,"parameters",dump(get(tool,"input_schema")));
                add_json(normalized.get(),"{\"type\":\"function\",\"function\":"+dump(tool)+"}");
            }
            json_object_object_add(req,"tools",normalized.release());
        }
        if(messages && get(req,"tool_choice") && !get(get(req,"tool_choice"),"name"))
            set_json(req,"tool_choice",dump(get(get(req,"tool_choice"),"type")));
    }
    void event(const string& type,const string& payload){
        client.send_all("event: "+type+"\ndata: {\"type\":"+json_quote(type)+
            (responses?",\"sequence_number\":"+to_string(sequence++):"")+","+payload+"}\n\n");
    }
    void begin(const string& identifier,int tokens){
        id=(responses?"resp_":"msg_")+identifier;
        base="{\"id\":"+json_quote(id)+",\"model\":"+json_quote(model);
        if(!stream) return;
        client.stream();
        if(responses){
            base+=",\"object\":\"response\",\"created_at\":"+to_string(time(nullptr));
            event("response.created","\"response\":"+base+",\"status\":\"in_progress\",\"output\":[]}");
        }else event("message_start","\"message\":"+base+
            ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
            "\"usage\":{\"input_tokens\":"+to_string(tokens)+",\"output_tokens\":0}}");
    }
    void piece(const string& text){
        if(!stream || text.empty()) return;
        if(!started_text){
            if(responses){
                event("response.output_item.added","\"output_index\":0,\"item\":{\"id\":\"msg_"+id+
                    "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}");
                event("response.content_part.added","\"item_id\":\"msg_"+id+
                    "\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
            }else event("content_block_start","\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}");
            started_text=true;
        }
        if(responses) event("response.output_text.delta","\"item_id\":\"msg_"+id+
            "\",\"output_index\":0,\"content_index\":0,\"delta\":"+json_quote(text));
        else event("content_block_delta","\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":"+json_quote(text)+"}");
    }
    void finish(J req,const string& text,const vector<FunctionCall>& calls,int in,int out,bool stopped){
        string usage="{\"input_tokens\":"+to_string(in)+",\"output_tokens\":"+to_string(out);
        string items;
        int index=0;
        if(!text.empty() || calls.empty()){
            if(responses){
                string part="{\"type\":\"output_text\",\"text\":"+json_quote(text)+",\"annotations\":[]}";
                items="{\"id\":\"msg_"+id+"\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":["+part+"]}";
                if(stream && started_text){
                    string ref="\"item_id\":\"msg_"+id+"\",\"output_index\":0,\"content_index\":0";
                    event("response.output_text.done",ref+",\"text\":"+json_quote(text));
                    event("response.content_part.done",ref+",\"part\":"+part);
                    event("response.output_item.done","\"output_index\":0,\"item\":"+items);
                }
            }else{
                items="{\"type\":\"text\",\"text\":"+json_quote(text)+"}";
                if(stream && started_text) event("content_block_stop","\"index\":0");
            }
            index++;
        }
        for(auto& call:calls){
            string item;
            string i=to_string(index++);
            if(responses){
                item="{\"id\":\"fc_"+call.id+"\",\"type\":\"function_call\",\"call_id\":"+json_quote(call.id)+
                    ",\"name\":"+json_quote(call.name)+",\"arguments\":"+json_quote(call.arguments)+",\"status\":\"completed\"}";
                if(stream){
                    event("response.output_item.added","\"output_index\":"+i+",\"item\":"+item);
                    event("response.function_call_arguments.done","\"output_index\":"+i+
                        ",\"item_id\":\"fc_"+call.id+"\",\"arguments\":"+json_quote(call.arguments));
                    event("response.output_item.done","\"output_index\":"+i+",\"item\":"+item);
                }
            }else{
                string prefix="{\"type\":\"tool_use\",\"id\":"+json_quote(call.id)+",\"name\":"+json_quote(call.name)+",\"input\":";
                item=prefix+call.arguments+"}";
                if(stream){
                    event("content_block_start","\"index\":"+i+",\"content_block\":"+prefix+"{}}");
                    event("content_block_delta","\"index\":"+i+",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":"+json_quote(call.arguments)+"}");
                    event("content_block_stop","\"index\":"+i);
                }
            }
            items+=(items.empty()?"":",")+item;
        }
        if(responses){
            if(!stream) base+=",\"object\":\"response\",\"created_at\":"+to_string(time(nullptr));
            string status=stopped?"completed":"incomplete";
            string body=base+",\"status\":"+json_quote(status)+",\"output\":["+items+"],\"usage\":"+usage+
                        ",\"total_tokens\":"+to_string(in+out)+"}}";
            if(flag(req,"store",true)){
                J history=get(req,"messages");
                add_json(history,"{\"role\":\"assistant\",\"content\":"+json_quote(text)+",\"tool_calls\":"+call_list(calls)+"}");
                store.put({id,model,body,dump(history)});
            }
            if(stream) event("response."+status,"\"response\":"+body);
            else client.respond(body);
        }else{
            string reason=!calls.empty()?"tool_use":stopped?"end_turn":"max_tokens";
            string stop="\"stop_reason\":"+json_quote(reason)+",\"stop_sequence\":null";
            if(stream){
                event("message_delta","\"delta\":{"+stop+"},\"usage\":{\"output_tokens\":"+to_string(out)+"}");
                client.send_all("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            }else client.respond(base+",\"type\":\"message\",\"role\":\"assistant\",\"content\":["+items+"],"+stop+",\"usage\":"+usage+"}}");
        }
    }
};
