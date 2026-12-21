#pragma once
#include "vision.h"
#include "tools.h"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

struct Text {
    vector<string> stops;
    string pending,output;
    function<void(const string&)> emit;
    bool flush(bool finalizing=false){
        if(pending.size()>=UINT32_MAX) throw length_error("Decoded text too long");
        auto length=pending.size(),count=stops.size();
        auto find_stop=[&](unsigned i){return pending.find(stops[i]);};
        auto stop_length=[&](unsigned i){return stops[i].size();};
        auto suffix_matches=[&](unsigned i,unsigned pos,unsigned n){
            return pending.compare(pos,n,stops[i],0,n)==0;
        };
        string piece;
        auto byte_at=[&](unsigned i){return uint8_t(pending[i]);};
        auto append_valid=[&](unsigned i,unsigned n){piece.append(pending,i,n);};
        auto replacement=[&]{piece+="\xef\xbf\xbd";};
        auto consume=[&](unsigned n){pending.erase(0,n);};
        auto publish_piece=[&]{output+=piece;emit(piece);};
#include "rattle/text_flush.inc"
    }
};

struct Tokenizer {
    vector<string> tokens=vector<string>(rattle::model::vocabulary);
    unordered_map<string,int> rank;
    unique_ptr<pcre2_code,decltype(&pcre2_code_free)> pattern{nullptr,pcre2_code_free};

    static string unbase64(const string& text) {
        if(text.size()>UINT32_MAX) throw length_error("Encoded input too long");
        auto length=text.size();
        string bytes;
        auto encoded_byte=[&](unsigned i){return uint8_t(text[i]);};
        auto invalid_base64=[]{throw invalid_argument("Invalid base64");};
        auto append_byte=[&](unsigned value){bytes.push_back(char(value));};
#include "rattle/token_bytes.inc"
        return bytes;
    }
    int first_special=rattle::model::first_special,end_id=rattle::model::end_id,tool_begin=rattle::model::tool_begin;
    explicit Tokenizer(const string& path){
        load_qwen4(path);
        const char* re=rattle::model::token_pattern;
        int err;
        size_t pos;
        pattern.reset(pcre2_compile((PCRE2_SPTR)re,PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&err,&pos,nullptr));
        if(!pattern) throw runtime_error("Cannot compile tokenizer pattern");
    }
    void load_qwen4(const string& path){
        ifstream file(path+"/"+rattle::model::tokenizer_files[0]);
        string encoded;
        int id;
        int expected=first_special;
        auto read_entry=[&]{return bool(file>>encoded>>id);};
        auto publish_entry=[&]{
            tokens.at(id)=unbase64(encoded);
            rank.emplace(tokens[id],id);
        };
        auto vocabulary_size=[&]{return rank.size();};
        auto invalid_vocabulary=[]{throw invalid_argument("Unknown Qwen4 BPE vocabulary");};
        Json cfg(nullptr,json_object_put);
        json_object_iterator cursor{},end{};
        auto open_specials=[&]{
            cfg=own(json_object_from_file((path+"/"+rattle::model::tokenizer_files[1]).c_str()));
            auto added=get(cfg.get(),"added_tokens_decoder");
            if(!json_object_is_type(added,json_type_object)) return false;
            cursor=json_object_iter_begin(added);
            end=json_object_iter_end(added);
            return true;
        };
        auto missing_specials=[]{throw invalid_argument("No special tokens");};
        auto next_special=[&]{return !json_object_iter_equal(&cursor,&end);};
        auto publish_special=[&]{
            auto id=stoi(json_object_iter_peek_name(&cursor));
            tokens.at(id)=str(get(json_object_iter_peek_value(&cursor),"content"));
            json_object_iter_next(&cursor);
        };
        auto start_matches=[&](unsigned i){return tokens.at(i)=="<|im_start|>";};
        auto close_matches=[&](unsigned i){return tokens.at(i)=="</think>";};
        auto wrong_template=[]{throw invalid_argument("Wrong chat template");};
#include "rattle/vocabulary.inc"
    }
    void merge(const string& piece,vector<int>& out) const {
        unsigned n=piece.size();
        auto token=rank.find(piece);
        auto whole_token=[&]{return token!=rank.end();};
        auto emit_token=[&]{out.push_back(token->second);};
        vector<unsigned> next,prev;
        auto allocate_links=[&]{next.resize(n);prev.resize(size_t(n)+1);};
        auto link=[&](unsigned start,unsigned end){next[start]=end;prev[end]=start;};
        auto following=[&](unsigned i){return next[i];};
        auto previous=[&](unsigned i){return prev[i];};
        auto invalidate=[&](unsigned i){next[i]=0;};
        using Candidate=array<unsigned,4>;
        vector<Candidate> queue;
        Candidate current{};
        auto heap=[&](bool push){
            auto size=queue.size(),sentinel=size_t(n);
            auto before=[&](unsigned a,unsigned b){
                auto field=[&](unsigned i,unsigned j){return queue[i][j];};
#include "rattle/bpe_order.inc"
            };
            auto exchange=[&](unsigned a,unsigned b){swap(queue[a],queue[b]);};
            auto take_first=[&]{
                current=queue.back();
                queue.pop_back();
                return current[1];
            };
#include "rattle/bpe_heap.inc"
        };
        auto ranked=[&](unsigned start,unsigned end){
            token=rank.find(piece.substr(start,end-start));
            return token!=rank.end();
        };
        auto enqueue=[&](unsigned start,unsigned mid,unsigned end){
            queue.push_back({unsigned(token->second),start,mid,end});
            heap(true);
        };
        auto pop_candidate=[&]{return heap(false);};
        auto middle=[&]{return current[2];};
        auto endpoint=[&]{return current[3];};
        auto emit_piece=[&](unsigned start,unsigned count){out.push_back(rank.at(piece.substr(start,count)));};
#include "rattle/bpe_merge.inc"
    }
    void encode(const string& s,vector<int>& out) const {
        if(s.size()>UINT32_MAX) throw length_error("Tokenizer input too long");
        auto length=s.size();
        unique_ptr<pcre2_match_data,decltype(&pcre2_match_data_free)> data(
            pcre2_match_data_create_from_pattern(pattern.get(),nullptr),pcre2_match_data_free);
        if(!data) throw runtime_error("Cannot allocate tokenizer matcher");
        auto match_end=[&](unsigned pos,bool checked){
            int rc=pcre2_match(pattern.get(),(PCRE2_SPTR)s.data(),s.size(),pos,
                               checked?PCRE2_NO_UTF_CHECK:0,data.get(),nullptr);
            if(rc<1) throw invalid_argument("Invalid UTF-8 input");
            return pcre2_get_ovector_pointer(data.get())[1];
        };
        auto merge_piece=[&](unsigned pos,unsigned count){merge(s.substr(pos,count),out);};
#include "rattle/token_encode.inc"
    }
    vector<int> chat(J messages,bool thinking=false,Vision* media=nullptr,J tools=nullptr,bool generation=true) const {
        if(!json_object_is_type(messages,json_type_array) || !json_object_array_length(messages))
            throw invalid_argument("Expected nonempty messages");
        vector<int> out;
        size_t messages_count=length(messages),tools_count=tools?length(tools):0;
        auto special=[&](int id){out.push_back(id);};
        auto newline=[&]{encode("\n",out);};
        auto system_role=[&]{encode("system\n",out);};
        auto assistant_role=[&]{encode("assistant\n",out);};
        auto effort=[&](bool high){
            encode(high?"Reasoning effort is set to high.":"Reasoning effort is set to off.",out);
        };
        auto tools_intro=[&]{
            encode("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",out);
        };
        auto tool_schema=[&](unsigned i){
            auto tool=element(tools,i);
            auto fn=get(tool,"function")?get(tool,"function"):tool;
            if(str(get(fn,"name")).empty()) throw invalid_argument("Empty tool name");
            encode("{\"type\":\"function\",\"function\":"+dump(fn)+"}",out);
        };
        auto tools_end=[&]{
            encode("</tools>\n\nIf you choose to call a function, use exactly this format:\n",out);
        };
        auto call_example=[&]{
            encode("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",out);
        };
        J msg=nullptr;
        string role;
        auto message_role=[&](unsigned i){
            msg=element(messages,i);
            role=str(get(msg,"role"));
            if(role!="tool" && role!="user" && role!="system" && role!="assistant")
                throw invalid_argument("Unsupported role");
            encode(role+"\n",out);
        };
        auto is_assistant=[&]{return role=="assistant";};
        auto is_tool=[&]{return role=="tool";};
        auto content=[&]{
            J body=get(msg,"content");
            if(json_object_is_type(body,json_type_array)){
                for(size_t j=0;j<json_object_array_length(body);j++){
                    J part=json_object_array_get_idx(body,j);
                    auto type=str(get(part,"type"));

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
                        J image=get(part,"image_url");
                        string url=str(get(image,"url")?get(image,"url"):image);
                        size_t comma=url.find(',');
                        if(!url.starts_with("data:image/") || comma==string::npos ||
                           !url.substr(0,comma).ends_with(";base64"))
                            throw invalid_argument("Use a base64 image data URL");
                        media->image(unbase64(url.substr(comma+1)),out);
                        continue;
                    }
                    if(type!="text") throw invalid_argument("Unknown content type");

                    encode(str(get(part,"text")),out);
                }
            }else if(body) encode(str(body),out);
            else if(!get(msg,"tool_calls")) throw invalid_argument("Missing message content");
        };
        auto call_count=[&]{
            J calls=get(msg,"tool_calls");
            return calls?length(calls):0;
        };
        auto tool_call=[&](unsigned i){encode(call_body(element(get(msg,"tool_calls"),i)),out);};
#include "rattle/chat_tokens.inc"
        return out;
    }
};
