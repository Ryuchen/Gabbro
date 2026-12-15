#pragma once
#include "tokenizer.h"
#include <numeric>
#include <set>

struct JsonOutput {
    const Tokenizer& tokenizer;
    unique_ptr<pcre2_code,decltype(&pcre2_code_free)> code{nullptr,pcre2_code_free};
    unique_ptr<pcre2_match_data,decltype(&pcre2_match_data_free)> match{nullptr,pcre2_match_data_free};
    string prefix;
    bool complete=false;
    static string literal(string text){
        string out;
        for(unsigned char c:text){
            char hex[5];
            snprintf(hex,sizeof(hex),"\\x%02x",c);
            out+=hex;
        }
        return out;
    }
    static string pattern(J schema){
        if(!json_object_is_type(schema,json_type_object)) throw invalid_argument("Expected schema");
        json_object_object_foreach(schema,key,value){
            string k=key;
            if(k!="type" && k!="properties" && k!="items" && k!="enum" && k!="required" &&
               k!="additionalProperties" && k!="description" && k!="title" && k!="const")
                throw invalid_argument("Unsupported schema keyword "+k);
        }
        if(auto item=get(schema,"const")) return literal(dump(item));
        if(auto items=get(schema,"enum")){
            if(!length(items)) throw invalid_argument("Empty enum");
            string choices;
            for(size_t i=0;i<length(items);i++) choices+=(i?"|":"")+literal(dump(element(items,i)));
            return "(?:"+choices+")";
        }
        string type=str(get(schema,"type"));
        if(type=="string") return "(?&s)";
        if(type=="integer") return "(?&i)";
        if(type=="number") return "(?&n)";
        if(type=="boolean") return "(?:true|false)";
        if(type=="null") return "null";
        if(type=="array"){
            string item=pattern(get(schema,"items"));
            if(item.size()>10000) throw invalid_argument("Array schema too complex");
            return "\\[\\s*(?:"+item+"(?:\\s*,\\s*"+item+")*)?\\s*\\]";
        }
        if(type!="object") throw invalid_argument("Unsupported schema type");
        auto props=get(schema,"properties"),required=get(schema,"required");
        if(!json_object_is_type(props,json_type_object) || !required ||
           size_t(json_object_object_length(props))!=length(required))
            throw invalid_argument("Expected a schema with all fields required");
        string fields;
        set<string> names;
        for(size_t i=0;i<length(required);i++){
            auto key=str(element(required,i));
            if(!names.insert(key).second) throw invalid_argument("Duplicate property");
            if(i) fields+="\\s*,\\s*";
            fields+=literal(json_quote(key))+"\\s*:\\s*"+pattern(get(props,key));
        }
        return "\\{\\s*"+fields+"\\s*\\}";
    }
    JsonOutput(const Tokenizer& t,J format):tokenizer(t){
        string type=str(get(format,"type")),root;
        if(type=="json_object") root="(?&o)";
        else if(type=="json_schema"){
            auto schema=get(get(format,"json_schema"),"schema");
            if(str(get(schema,"type"))!="object" || dump(schema).size()>8192)
                throw invalid_argument("Expected object schema up to 8192 bytes");
            root=pattern(schema);
        }else throw invalid_argument("Unsupported response format");
        string expr=R"json((?(DEFINE)
(?<s>"(?:[^\x00-\x1f"\\]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*")
(?<i>-?(?:0|[1-9][0-9]*))
(?<n>(?&i)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)
(?<v>(?&s)|(?&n)|true|false|null|(?&o)|(?&a))
(?<p>(?&s)\s*:\s*(?&v))
(?<o>\{\s*(?:(?&p)(?:\s*,\s*(?&p))*)?\s*\})
(?<a>\[\s*(?:(?&v)(?:\s*,\s*(?&v))*)?\s*\])
)\A\s*)json"+root+"\\s*\\z";
        int error;
        size_t pos;
        code.reset(pcre2_compile((PCRE2_SPTR)expr.data(),expr.size(),PCRE2_EXTENDED,&error,&pos,nullptr));
        if(!code) throw invalid_argument("Schema exceeds grammar limits");
        match.reset(pcre2_match_data_create_from_pattern(code.get(),nullptr));
        if(!match) throw runtime_error("Cannot allocate JSON matcher");
    }
    int choose(const float* scores,int size){
        if(complete) return tokenizer.end_id;
        vector<int> order(size);
        iota(order.begin(),order.end(),0);
        // Iterate highest-score tokens first, stopping at the first viable prefix.
        auto lower=[&](int a,int b){return scores[a]<scores[b];};
        make_heap(order.begin(),order.end(),lower);
        while(!order.empty()){
            int id=order.front();
            pop_heap(order.begin(),order.end(),lower);
            order.pop_back();
            auto& piece=tokenizer.tokens.at(id);
            if(piece.empty() || id>=tokenizer.first_special) continue;
            prefix+=piece;
            int rc=pcre2_match(code.get(),(PCRE2_SPTR)prefix.data(),prefix.size(),0,PCRE2_PARTIAL_SOFT,match.get(),nullptr);
            if(rc>=0 || rc==PCRE2_ERROR_PARTIAL){
                complete=rc>=0;
                return id;
            }
            if(rc!=PCRE2_ERROR_NOMATCH) throw invalid_argument("JSON grammar limit reached");
            prefix.resize(prefix.size()-piece.size());
        }
        throw runtime_error("No valid JSON continuation");
    }
};

struct Logprobs {
    const Tokenizer& tokenizer;
    int count;
    string entries;
    static string token_text(const string& raw){
        Text text;
        text.emit=[](const string&){};
        text.pending=raw;
        text.flush(true);
        return json_quote(text.output);
    }
    void add(const float* scores,int size,int selected){
        if(selected==tokenizer.end_id || selected==tokenizer.first_special) return;
        vector<int> order(size);
        iota(order.begin(),order.end(),0);
        partial_sort(order.begin(),order.begin()+max(1,count),order.end(),[&](int a,int b){return scores[a]>scores[b];});
        double sum=0,peak=scores[order.front()];
        for(int i=0;i<size;i++) sum+=exp(scores[i]-peak);
        auto logz=log(sum)+peak;
        auto fields=[&](int id){
            auto& raw=tokenizer.tokens.at(id);
            string bytes;
            for(unsigned char c:raw) bytes+=(bytes.empty()?"":",")+to_string(c);
            return "\"token\":"+token_text(raw)+",\"bytes\":["+bytes+"],\"logprob\":"+to_string(scores[id]-logz);
        };
        string top;
        for(int i=0;i<count;i++) top+=(i?",{":"{")+fields(order[i])+"}";
        entries+=(entries.empty()?"{":",{")+fields(selected)+",\"top_logprobs\":["+top+"]}";
    }
};
