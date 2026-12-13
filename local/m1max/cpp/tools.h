#pragma once
#include "http.h"

inline size_t length(J list){
    if(!json_object_is_type(list,json_type_array)) throw invalid_argument("Expected array");
    return json_object_array_length(list);
}
inline J element(J list,size_t i){
    if(i>=length(list)) throw invalid_argument("Invalid array index");
    return json_object_array_get_idx(list,i);
}
inline J function_for(J tools,const string& name){
    for(size_t i=0;i<length(tools);i++){
        auto tool=element(tools,i);
        auto fn=get(tool,"function")?get(tool,"function"):tool;
        if(str(get(fn,"name"))==name) return fn;
    }
    return nullptr;
}
inline string call_body(J call){
    auto fn=get(call,"function");
    auto args=get(fn,"arguments");
    auto body=own(json_tokener_parse(str(args).c_str()));
    if(!json_object_is_type(body.get(),json_type_object)) throw invalid_argument("Expected tool argument object");
    string s="<function="+str(get(fn,"name"))+">\n";
    json_object_object_foreach(body.get(),key,value){
        auto v=json_object_is_type(value,json_type_string)?str(value):dump(value);
        s+="<parameter="+string(key)+">\n"+v+"\n</parameter>\n";
    }
    return s+"</function>\n";
}

struct FunctionCall {
    string id,name,arguments;
    string openai(bool stream=false,int index=0) const {
        return string("{")+(stream?"\"index\":"+to_string(index)+",":"")+
            "\"type\":\"function\",\"id\":"+json_quote(id)+",\"function\":{\"name\":"+json_quote(name)+
            ",\"arguments\":"+json_quote(arguments)+"}}";
    }
};

// A tool call is returned to the caller. The server never executes generated instructions.
inline vector<FunctionCall> calls_from(string& text,J tools,const string& id){
    vector<FunctionCall> calls;
    if(!tools) return calls;
    size_t cursor=0;
    string plain;
    while(true){
        size_t start=text.find("<tool_call>",cursor);
        if(start==string::npos) break;
        size_t close=text.find("</tool_call>",start+11);
        if(close==string::npos) return {};
        auto body=text.substr(start+11,close-start-11);
        size_t f=body.find("<function="),end=body.find('>',f);
        if(f==string::npos || end==string::npos || body.find("</function>",end)==string::npos) return {};
        string name=body.substr(f+10,end-f-10);
        J fn=function_for(tools,name);
        if(!fn) return {};
        auto props=get(get(fn,"parameters"),"properties");
        auto args=own(json_object_new_object());
        while(true){
            auto a=body.find("<parameter=",end);
            if(a==string::npos) break;
            auto b=body.find('>',a),d=body.find("</parameter>",b);
            if(b==string::npos || d==string::npos) return {};
            auto key=body.substr(a+11,b-a-11);
            auto value=body.substr(b+1,d-b-1);
            if(value.starts_with('\n')) value.erase(0,1);
            if(value.ends_with('\n')) value.pop_back();
            J type=get(get(props,key),"type");
            bool literal=type && str(type)!="string";
            J v=literal?json_tokener_parse(value.c_str()):nullptr;
            if(!v) v=json_object_new_string_len(value.data(),int(value.size()));
            json_object_object_add(args.get(),key.c_str(),v);
            end=d+12;
        }
        calls.push_back({"call_"+id+"_"+to_string(calls.size()),name,dump(args.get())});
        plain+=text.substr(cursor,start-cursor);
        cursor=close+12;
    }
    if(!calls.empty()){
        text=plain+text.substr(cursor);
        if(text.find_first_not_of(" \n\t\r")==string::npos) text.clear();
    }
    return calls;
}
inline string call_list(const vector<FunctionCall>& calls,bool stream=false){
    string list="[";
    for(size_t i=0;i<calls.size();i++) list+=(i?",":"")+calls[i].openai(stream,int(i));
    return list+"]";
}
