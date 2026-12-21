#pragma once
#include "tokenizer.h"
#include "decode.h"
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
        constexpr auto& allowed=rattle::model::schema_keywords;
        auto keywords=size(allowed);
        auto cursor=json_object_iter_begin(schema),end=json_object_iter_end(schema);
        auto has_keyword=[&]{return !json_object_iter_equal(&cursor,&end);};
        auto recognizes=[&](unsigned i){return string_view(allowed[i])==json_object_iter_peek_name(&cursor);};
        auto reject_keyword=[&]{throw invalid_argument(string("Unsupported schema keyword ")+json_object_iter_peek_name(&cursor));};
        auto next_keyword=[&]{json_object_iter_next(&cursor);};
        auto fixed=get(schema,"const"),items=get(schema,"enum");
        bool constant=fixed,choices=items;
        string result,item,field_name;
        auto constant_value=[&]{result=literal(dump(fixed));};
        auto choice_count=[&]{return length(items);};
        auto empty_enum=[]{throw invalid_argument("Empty enum");};
        auto begin_choices=[&]{result="(?:";};
        auto separator=[&]{result+="|";};
        auto choice=[&](unsigned i){result+=literal(dump(element(items,i)));};
        auto end_choices=[&]{result+=")";};
        constexpr auto& rules=rattle::model::schema_rules;
        static_assert(size(rules)==size(rattle::model::schema_names));
        auto primitives=size(rules);
        string type;
        auto read_type=[&]{type=str(get(schema,"type"));};
        auto primitive=[&](unsigned i){return type==rattle::model::schema_names[i];};
        auto emit_primitive=[&](unsigned i){result=rules[i];};
        auto is_array=[&]{return type=="array";};
        auto read_item=[&]{item=pattern(get(schema,"items"));return item.size();};
        auto complex_array=[]{throw invalid_argument("Array schema too complex");};
        auto emit_array=[&]{
            result=rattle::model::array_begin+item+rattle::model::array_separator+item+rattle::model::array_end;
        };
        auto is_object=[&]{return type=="object";};
        auto unsupported_type=[]{throw invalid_argument("Unsupported schema type");};
        auto props=get(schema,"properties"),required=get(schema,"required");
        auto has_properties=[&]{return json_object_is_type(props,json_type_object);};
        auto has_required=[&]{return required!=nullptr;};
        auto property_count=[&]{return json_object_object_length(props);};
        auto required_count=[&]{return length(required);};
        auto missing_fields=[]{throw invalid_argument("Expected a schema with all fields required");};
        auto begin_object=[&]{result=rattle::model::object_begin;};
        set<string> names;
        auto read_field=[&](unsigned i){
            field_name=str(element(required,i));
            return names.insert(field_name).second;
        };
        auto duplicate_field=[]{throw invalid_argument("Duplicate property");};
        auto field_separator=[&]{result+=rattle::model::field_separator;};
        auto emit_field=[&]{result+=literal(json_quote(field_name))+rattle::model::value_separator+pattern(get(props,field_name));};
        auto end_object=[&]{result+=rattle::model::object_end;};
#include "rattle/grammar_schema.inc"
        return result;
    }
    JsonOutput(const Tokenizer& t,J format):tokenizer(t){
        string type=str(get(format,"type")),root;
        bool generic=type=="json_object",constrained=type=="json_schema";
        J schema=nullptr;
        auto generic_object=[&]{root=rattle::model::object_rule;};
        auto object_type=[&]{
            schema=get(get(format,"json_schema"),"schema");
            return str(get(schema,"type"))=="object";
        };
        auto schema_size=[&]{return dump(schema).size();};
        auto invalid_schema=[]{throw invalid_argument("Expected object schema up to 8192 bytes");};
        auto compile_schema=[&]{root=pattern(schema);};
        auto unsupported_format=[]{throw invalid_argument("Unsupported response format");};
#include "rattle/grammar_root.inc"
        string expr=rattle::model::json_grammar+root+rattle::model::json_end;
        int error;
        size_t pos;
        code.reset(pcre2_compile((PCRE2_SPTR)expr.data(),expr.size(),PCRE2_EXTENDED,&error,&pos,nullptr));
        if(!code) throw invalid_argument("Schema exceeds grammar limits");
        match.reset(pcre2_match_data_create_from_pattern(code.get(),nullptr));
        if(!match) throw runtime_error("Cannot allocate JSON matcher");
    }
    int choose(const float* scores,int size){
        auto end_id=tokenizer.end_id;
        auto viable=[&](unsigned id){
            auto& piece=tokenizer.tokens.at(id);
            auto first_special=tokenizer.first_special;
            bool empty=piece.empty();
            auto append_piece=[&]{prefix+=piece;};
            auto match_status=[&]{
                int rc=pcre2_match(code.get(),(PCRE2_SPTR)prefix.data(),prefix.size(),0,PCRE2_PARTIAL_SOFT,match.get(),nullptr);
                if(rc>=0) return 1;
                if(rc==PCRE2_ERROR_PARTIAL) return 2;
                return rc==PCRE2_ERROR_NOMATCH?0:3;
            };
            auto mark_complete=[&]{complete=true;};
            auto undo_piece=[&]{prefix.resize(prefix.size()-piece.size());};
            auto grammar_error=[]{throw invalid_argument("JSON grammar limit reached");};
#include "rattle/grammar_token.inc"
        };
        auto first_viable=[&]{
            vector<int> order;
            return Sampling::rank_tokens(scores,size,size,order,viable);
        };
        auto exhausted=[]{throw runtime_error("No valid JSON continuation");};
#include "rattle/grammar_select.inc"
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
        int first_special=tokenizer.first_special,end_id=tokenizer.end_id;
        vector<int> order;
        auto rank_candidates=[&](unsigned k){Sampling::rank_tokens(scores,size,k,order);};
        auto candidate=[&](unsigned i){return order[i];};
        auto score=[&](unsigned i){return scores[i];};
        auto exponential=[](double x){return exp(x);};
        auto logarithm=[](double x){return log(x);};
        auto fields=[&](int id,double log_probability){
            auto& raw=tokenizer.tokens.at(id);
            string bytes;
            for(unsigned char c:raw) bytes+=(bytes.empty()?"":",")+to_string(c);
            return "\"token\":"+token_text(raw)+",\"bytes\":["+bytes+"],\"logprob\":"+to_string(log_probability);
        };
        string top;
        auto top_entry=[&](int id,double value){top+=(top.empty()?"{":",{")+fields(id,value)+"}";};
        auto selected_entry=[&](int id,double value){
            entries+=(entries.empty()?"{":",{")+fields(id,value)+",\"top_logprobs\":["+top+"]}";
        };
#include "rattle/sample_logz.inc"
    }
};
