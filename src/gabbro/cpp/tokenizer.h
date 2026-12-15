#pragma once
#include "vision.h"
#include "tools.h"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <queue>

struct Tokenizer {
    vector<string> tokens=vector<string>(248320);
    unordered_map<string,int> rank;
    unique_ptr<pcre2_code,decltype(&pcre2_code_free)> pattern{nullptr,pcre2_code_free};

    static string unbase64(const string& text) {
        static const string alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        unsigned acc=0;
        int bits=0;
        string bytes;
        for(char ch:text){
            if(ch=='=') break;
            auto v=alphabet.find(ch);
            if(v==string::npos) throw invalid_argument("Invalid base64");
            acc=(acc<<6)|v;
            bits+=6;
            if(bits>=8){bits-=8; bytes.push_back(char(acc>>bits));}
        }
        return bytes;
    }
    int first_special=248044,end_id=248046,tool_begin=248058;
    bool dense=false,qwen3=false,inkling=false;
    string ink_pattern;
    void byte_bpe(const string& path,J cfg){
        dense=!inkling;
        qwen3=str(get(cfg,"model_type"))=="qwen3";
        auto size=inkling?200058:num(cfg,"vocab_size");
        if(size<151646 || size>1000000) throw invalid_argument("Invalid Qwen vocabulary");
        tokens.resize(size);
        auto data=own(json_object_from_file((path+"/tokenizer.json").c_str()));
        auto model=get(data.get(),"model"),vocab=get(model,"vocab");
        if(!json_object_is_type(vocab,json_type_object)) throw invalid_argument("Missing BPE vocabulary");
        int bytes[512];
        fill_n(bytes,512,-1);
        int next=256;
        for(int i=0;i<256;i++){
            int code=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174?i:next++;
            bytes[code]=i;
        }
        json_object_object_foreach(vocab,key,value){
            string piece;
            for(auto p=reinterpret_cast<const unsigned char*>(key);*p;p++){
                int code=*p;
                if(code>=128){
                    if(code<194 || code>199 || (p[1]&192)!=128) throw invalid_argument("Invalid byte vocabulary");
                    code=((code&31)<<6)|(p[1]&63);
                    ++p;
                }
                if(bytes[code]<0) throw invalid_argument("Invalid BPE character");
                piece+=char(bytes[code]);
            }
            int id=json_object_get_int(value);
            tokens.at(id)=piece;
            rank.emplace(piece,id);
        }
        first_special=int(rank.size());
        auto added=get(data.get(),"added_tokens");
        for(size_t i=0;i<length(added);i++){
            auto token=element(added,i);
            tokens.at(num(token,"id"))=str(get(token,"content"));
        }
        if(inkling){
            end_id=200006;
            auto split=element(get(get(data.get(),"pre_tokenizer"),"pretokenizers"),0);
            ink_pattern=str(get(get(split,"pattern"),"Regex"));
            if(first_special!=199998 || tokens[200000]!="<|message_user|>" ||
               tokens[200010]!="<|end_message|>" || ink_pattern.empty())
                throw invalid_argument("Unsupported Inkling BPE variant");
            return;
        }
        end_id=151645;tool_begin=151657;
        if(first_special!=151643 || tokens[151644]!="<|im_start|>" || tokens[end_id]!="<|im_end|>")
            throw invalid_argument("Unsupported Qwen BPE variant");
    }
    explicit Tokenizer(const string& path){
        auto config=own(json_object_from_file((path+"/config.json").c_str()));
        J type=get(config.get(),"model_type");
        inkling=type && str(type)=="inkling2_loop";
        if(inkling) byte_bpe(path,get(config.get(),"text_config"));
        else if(type && (str(type)=="qwen3" || str(type)=="qwen2")) byte_bpe(path,config.get());
        else load_qwen4(path);
        const char* re=inkling?ink_pattern.c_str():dense?
            R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re":
            R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
        int err;
        size_t pos;
        pattern.reset(pcre2_compile((PCRE2_SPTR)re,PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&err,&pos,nullptr));
        if(!pattern) throw runtime_error("Cannot compile tokenizer pattern");
    }
    void load_qwen4(const string& path){
        ifstream file(path+"/tiktoken.model");
        string encoded;
        int id;
        while(file>>encoded>>id){
            tokens.at(id)=unbase64(encoded);
            rank.emplace(tokens[id],id);
        }
        if(rank.size()!=248044) throw runtime_error("Unknown Qwen4 BPE vocabulary");
        auto cfg=own(json_object_from_file((path+"/tokenizer_config.json").c_str()));
        J added=get(cfg.get(),"added_tokens_decoder");
        if(!added) throw runtime_error("No special tokens");
        json_object_object_foreach(added,key,info) {
            tokens.at(stoi(key))=str(get(info,"content"));
        }
        if(tokens[248045]!="<|im_start|>" || tokens[248069]!="</think>")
            throw runtime_error("Wrong chat template");
    }
    void merge(const string& piece,vector<int>& out) const {
        if(auto it=rank.find(piece);it!=rank.end()){out.push_back(it->second);return;}
        int n=int(piece.size());
        vector<int> next(n+1),prev(n+1);
        for(int i=0;i<=n;i++){next[i]=i+1;prev[i]=i-1;}
        using Candidate=tuple<int,int,int,int>;
        priority_queue<Candidate,vector<Candidate>,greater<>> queue;
        auto push=[&](int i){
            if(i<0 || next[i]>=n) return;
            int j=next[i],end=next[j];
            auto it=rank.find(piece.substr(i,end-i));
            if(it!=rank.end()) queue.emplace(it->second,i,j,end);
        };
        for(int i=0;i<n;i++) push(i);
        while(!queue.empty()){
            auto [_,i,j,end]=queue.top();
            queue.pop();
            if(next[i]!=j || next[j]!=end) continue;
            next[i]=end;
            next[j]=-1;
            prev[end]=i;
            push(prev[i]);
            push(i);
        }
        for(int i=0;i<n;i=next[i]) out.push_back(rank.at(piece.substr(i,next[i]-i)));
    }
    void encode(const string& s,vector<int>& out) const {
        unique_ptr<pcre2_match_data,decltype(&pcre2_match_data_free)> data(
            pcre2_match_data_create_from_pattern(pattern.get(),nullptr),pcre2_match_data_free);
        for(size_t pos=0;pos<s.size();){
            int rc=pcre2_match(pattern.get(),(PCRE2_SPTR)s.data(),s.size(),pos,
                               pos?PCRE2_NO_UTF_CHECK:0,data.get(),nullptr);
            if(rc<1) throw invalid_argument("Invalid UTF-8 input");
            auto end=pcre2_get_ovector_pointer(data.get())[1];
            merge(s.substr(pos,end-pos),out);
            pos=end;
        }
    }
    static void append_image(J part,Vision& media,vector<int>& out){
        J image=get(part,"image_url");
        string url=str(get(image,"url")?get(image,"url"):image);
        size_t comma=url.find(',');
        if(!url.starts_with("data:image/") || comma==string::npos ||
           !url.substr(0,comma).ends_with(";base64"))
            throw invalid_argument("Use a base64 image data URL");
        media.image(unbase64(url.substr(comma+1)),out);
    }
    vector<int> chat(J messages,bool thinking=false,Vision* media=nullptr,J tools=nullptr,bool generation=true) const {
        if(!json_object_is_type(messages,json_type_array) || !json_object_array_length(messages))
            throw invalid_argument("Expected nonempty messages");
        vector<int> out;
        if(inkling){
            if(tools && length(tools)) throw invalid_argument("Inkling tool use unavailable");
            bool effort=false;
            auto instruction=[&]{
                out.insert(out.end(),{200002,200004});
                encode(thinking?"Thinking effort level: 0.9":"Thinking effort level: 0",out);
                out.push_back(200010);effort=true;
            };
            for(size_t i=0;i<length(messages);i++){
                auto msg=element(messages,i);
                auto role=str(get(msg,"role"));
                if(role!="system" && !effort) instruction();
                int id=role=="user"?200000:role=="assistant"?200001:role=="system"?200002:0;
                if(!id || get(msg,"tool_calls")) throw invalid_argument("Unsupported Inkling message");
                auto text=[&](J value){
                    out.insert(out.end(),{id,200004});
                    encode(str(value),out);out.push_back(200010);
                };
                auto body=get(msg,"content");
                if(json_object_is_type(body,json_type_array)){
                    for(size_t j=0;j<length(body);j++){
                        auto part=element(body,j);
                        auto type=str(get(part,"type"));
                        if(type=="text") text(get(part,"text"));
                        else if(type=="image_url" && media){
                            out.insert(out.end(),{id,200005});
                            append_image(part,*media,out);
                            out.push_back(200010);
                        }else throw invalid_argument("Unsupported Inkling content");
                    }
                }else text(body);
                if(id==200001) out.push_back(end_id);
            }
            if(!effort) instruction();
            if(generation && !thinking) out.insert(out.end(),{200001,200004});
            return out;
        }
        auto role=[&](const string& r){
            out.push_back(dense?151644:248045);
            encode(r+"\n",out);
        };
        if(!dense){
            role("system");
            encode(thinking?"Reasoning effort is set to high.":"Reasoning effort is set to off.",out);
            out.push_back(end_id);
            encode("\n",out);
        }
        if(tools && length(tools)){
            role("system");
            encode("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",out);
            for(size_t i=0;i<length(tools);i++){
                auto tool=element(tools,i);
                auto fn=get(tool,"function")?get(tool,"function"):tool;
                if(str(get(fn,"name")).empty()) throw invalid_argument("Empty tool name");
                encode("{\"type\":\"function\",\"function\":"+dump(fn)+"}",out);
                encode("\n",out);
            }
            encode("</tools>\n\nIf you choose to call a function, use exactly this format:\n",out);
            out.push_back(tool_begin);
            encode("\n",out);
            encode("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",out);
            out.insert(out.end(),{tool_begin+1,end_id});
            encode("\n",out);
        }
        for(size_t i=0;i<json_object_array_length(messages);i++){


            J msg=json_object_array_get_idx(messages,i);
            string r=str(get(msg,"role"));
            if(r!="tool" && r!="user" && r!="system" && r!="assistant") throw invalid_argument("Unsupported role");
            role(r);
            if(!dense && r=="assistant") out.insert(out.end(),{248068,248069});
            J body=get(msg,"content");
            if(json_object_is_type(body,json_type_array)){
                for(size_t j=0;j<json_object_array_length(body);j++){
                    J part=json_object_array_get_idx(body,j);
                    auto type=str(get(part,"type"));
                    if(dense && type!="text") throw invalid_argument("Text-only model");
                    if(type=="video_url" && media){
                        J video=get(part,type);
                        string url=str(get(video,"url")?get(video,"url"):video);
                        size_t comma=url.find(',');
                        if(!url.starts_with("data:video/") || comma==string::npos ||
                           !url.substr(0,comma).ends_with(";base64"))
                            throw invalid_argument("Expected inline video");
                        video_frames(unbase64(url.substr(comma+1)),[&](double t,CGImageRef a,CGImageRef b){
                            char stamp[48];
                            snprintf(stamp,sizeof(stamp),"<%.1f seconds>",t);
                            encode(stamp,out);
                            media->append(a,b,out);
                        });
                        continue;
                    }
                    if(type=="image_url" && media){
                        append_image(part,*media,out);
                        continue;
                    }
                    if(type!="text") throw invalid_argument("Unknown content type");

                    encode(str(get(part,"text")),out);
                }
            }else if(body) encode(str(body),out);
            else if(!get(msg,"tool_calls")) throw invalid_argument("Missing message content");
            if(r=="assistant" && get(msg,"tool_calls")){
                J calls=get(msg,"tool_calls");
                for(size_t j=0;j<length(calls);j++){
                    out.push_back(tool_begin);
                    encode("\n",out);
                    encode(call_body(element(calls,j)),out);
                    out.push_back(tool_begin+1);
                }
            }
            if(r=="tool") encode("\n",out);

            out.push_back(end_id);
            encode("\n",out);
        }
        if(!generation) return out;
        role("assistant");
        if(dense){
            if(qwen3 && !thinking){
                out.push_back(151667);
                encode("\n\n",out);
                out.push_back(151668);
                encode("\n\n",out);
            }
            return out;
        }
        out.push_back(248068);
        if(!thinking) out.push_back(248069);
        return out;
    }
};
