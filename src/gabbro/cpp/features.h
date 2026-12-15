#pragma once
#include "registry.h"

inline vector<int> input_tokens(const Tokenizer& tokenizer,J input){
    vector<int> ids;
    if(json_object_is_type(input,json_type_string)) tokenizer.encode(str(input),ids);
    else{
        for(size_t i=0;i<length(input);i++){
            auto id=element(input,i);
            if(!json_object_is_type(id,json_type_int) || json_object_get_int64(id)<0 ||
               json_object_get_int64(id)>=int64_t(tokenizer.tokens.size())) throw invalid_argument("Invalid token ID");
            ids.push_back(json_object_get_int(id));
        }
    }
    return ids;
}

struct Readout {
    Engine& engine;
    int used=0;
    A hidden(const vector<int>& ids){
        if(ids.empty() || ids.size()>16384) throw invalid_argument("Invalid input length");
        used+=int(ids.size());
        if(engine.weights.inkling){
            InklingSession session(engine.weights);
            optional<A> out;
            for(int i=0;i<int(ids.size());i+=128)
                out=session.forward({ids.begin()+i,ids.begin()+min(i+128,int(ids.size()))});
            return rows(*out,out->shape(0)-1,out->shape(0));
        }
        if(engine.weights.dense){
            DenseSession s(engine.weights);
            optional<A> tail;
            for(int i=0;i<int(ids.size());i+=1024)
                tail=s.forward({ids.begin()+i,ids.begin()+min(i+1024,int(ids.size()))});
            return *tail;
        }
        Session session(engine.weights);
        optional<A> tail;
        for(int i=0;i<int(ids.size());i+=1024){
            int end=min(i+1024,int(ids.size()));
            auto h=session.forward({ids.begin()+i,ids.begin()+end});
            tail=rows(h,end-i-1,end-i);
            mx::eval(*tail);
        }
        return session.mix(engine.weights.root+"hyper_connection_mixer.",*tail,false).first;
    }
    A representation(J input){
        auto h=fp32(hidden(input_tokens(engine.tokenizer,input)));
        return mx::reshape(h*mx::rsqrt(mx::sum(mx::square(h))+A(1e-12f)),{engine.weights.width});
    }
    void embeddings(Http& client,J req,const string& model){
        if(get(req,"encoding_format") && str(get(req,"encoding_format"))!="float")
            throw invalid_argument("Expected float encoding");
        integer(req,"dimensions",engine.weights.width,engine.weights.width,engine.weights.width);
        J input=get(req,"input");
        bool multiple=json_object_is_type(input,json_type_array) && length(input) &&
            !json_object_is_type(element(input,0),json_type_int);
        size_t count=multiple?length(input):1;
        if(count>64) throw invalid_argument("Too many inputs");
        string items;
        for(size_t start=0;start<count;start+=server_options.embeddings){
            vector<A> batch;
            for(size_t i=start;i<min(count,start+server_options.embeddings);i++)
                batch.push_back(mx::contiguous(representation(multiple?element(input,i):input)));
            mx::eval(batch);
            for(size_t i=start;i<start+batch.size();i++){
                auto& v=batch[i-start];
                auto vec=own(json_object_new_array());
                for(int j=0;j<engine.weights.width;j++)json_object_array_add(vec.get(),json_object_new_double(v.data<float>()[j]));
                if(i)items+=",";
                items+="{\"object\":\"embedding\",\"index\":"+to_string(i)+",\"embedding\":"+dump(vec.get())+"}";
            }
        }
        client.respond("{\"object\":\"list\",\"model\":"+json_quote(model)+",\"data\":["+items+
            "],\"pooling\":\"normalized_last_hidden_state\",\"usage\":{\"prompt_tokens\":"+to_string(used)+
            ",\"total_tokens\":"+to_string(used)+"}}");
    }
    vector<float> probabilities(const string& prompt,const vector<string>& labels){
        auto messages=own(json_tokener_parse(("[{\"role\":\"user\",\"content\":"+json_quote(prompt)+"}]").c_str()));
        auto x=hidden(engine.tokenizer.chat(messages.get()));
        auto logits=engine.weights.inkling?InklingSession(engine.weights).logits(x):engine.weights.linear(engine.weights.head,x);
        vector<int> ids;
        for(auto& label:labels){
            vector<int> token;
            engine.tokenizer.encode(label,token);
            if(token.size()!=1) throw invalid_argument("Readout label must encode to one token");
            ids.push_back(token[0]);
        }
        auto selected=mx::take(logits,A(ids.begin(),{int(ids.size())},mx::int32),1);
        auto scores=mx::softmax(fp32(selected),1,true);
        mx::eval(scores);
        return {scores.data<float>(),scores.data<float>()+ids.size()};
    }
    void decisions(Http& client,J req,const string& model,bool legacy){
        J input=get(req,legacy?"state":"input"),questions=get(req,"questions");
        if(!input || !questions) throw invalid_argument("Expected input and questions");
        if(get(req,"videos") || get(req,"images"))
            throw invalid_argument("Use chat completions for media");
        vector<pair<string,J>> tasks;
        if(legacy){
            if(!json_object_is_type(questions,json_type_object)) throw invalid_argument("Expected named questions");
            json_object_object_foreach(questions,key,value){tasks.emplace_back(key,value);}
        }else for(size_t i=0;i<length(questions);i++){
            auto q=element(questions,i);
            tasks.emplace_back(str(get(q,"name")),q);
        }
        if(tasks.empty() || tasks.size()>32) throw invalid_argument("Expected 1 to 32 questions");
        string answers;
        for(auto& [name,q]:tasks){
            string kind=str(get(q,"type"));
            string instruction=get(q,"instructions")?dump(get(q,"instructions")):name;
            string prompt="Input\n"+dump(input)+"\nQuestion\n"+instruction;
            if(!answers.empty()) answers+=",";
            if(legacy) answers+=json_quote(name)+":";
            answers+="{\"type\":"+json_quote(kind);
            if(!legacy) answers+=",\"name\":"+json_quote(name);
            if(kind=="noul" || kind=="predicate"){
                auto p=probabilities(prompt+"\nAnswer only yes or no.",{"yes","no"});
                answers+=(legacy?",\"noul\":" : ",\"probability\":")+to_string(p.front())+"}";
                continue;
            }
            if(kind!="choice" && kind!="score") throw invalid_argument("Expected predicate, choice or score");
            bool choice=kind=="choice";
            J options=get(q,legacy?"criteria":choice?"choices":"levels");
            vector<string> values,labels,descriptions;
            if(legacy && json_object_is_type(options,json_type_object)){
                json_object_object_foreach(options,key,value){
                    values.push_back(json_quote(key));
                    descriptions.push_back(string(key)+" "+dump(value));
                }
            }else{
                for(size_t i=0;i<length(options);i++){
                    J opt=element(options,i);
                    values.push_back(choice?dump(legacy?opt:get(opt,"value")):to_string(i));
                    descriptions.push_back(dump(opt));
                }
            }
            if(values.size()<2 || values.size()>26) throw invalid_argument("Expected 2 to 26 choices");
            for(size_t i=0;i<values.size();i++){
                labels.emplace_back(1,char('A'+i));
                prompt+="\n"+labels.back()+". "+descriptions[i];
            }
            auto scores=probabilities(prompt+"\nReply with only the letter.",labels);
            size_t best=max_element(scores.begin(),scores.end())-scores.begin();
            answers+=(choice?",\"choice\":" : ",\"score\":")+values[best]+",\"confidence\":"+to_string(scores[best]);
            answers+=legacy?",\"probabilities\":{" : ",\"probabilities\":[";
            for(size_t i=0;i<values.size();i++){
                if(i) answers+=",";
                if(legacy) answers+=(choice?values[i]:json_quote(values[i]))+":"+to_string(scores[i]);
                else{
                    answers+="{\"value\":"+values[i]+",\"probability\":"+to_string(scores[i]);
                    if(!choice) answers+=",\"label\":"+dump(get(element(options,i),"label"));
                    answers+="}";
                }
            }
            answers+=legacy?"}}":"]}";
        }
        client.respond(string("{")+(legacy?"":"\"object\":\"decision\",")+"\"model\":"+json_quote(model)+
            ",\"answers\":"+(legacy?"{":"[")+answers+(legacy?"}":"]")+
            ",\"usage\":{\"input_tokens\":"+to_string(used)+",\"output_tokens\":0}}");
    }
    void rerank(Http& client,J req,const string& model){
        auto text=[](J item){return str(get(item,"text")?get(item,"text"):item);};
        auto query=text(get(req,"query"));
        J docs=get(req,"documents");
        int count=int(length(docs));
        if(!count || count>64) throw invalid_argument("Expected 1 to 64 documents");
        auto top=integer(req,"top_n",count,1,count);
        string instruction=get(req,"instruction")?str(get(req,"instruction")):"Is the document relevant to the query?";
        vector<pair<float,int>> results;
        for(int i=0;i<count;i++){
            auto prompt=instruction+"\nQuery: "+query+"\nDocument: "+text(element(docs,i))+
                "\nAnswer only yes or no.";
            results.emplace_back(probabilities(prompt,{"yes","no"})[0],i);
        }
        stable_sort(results.begin(),results.end(),[](auto& a,auto& b){return a.first>b.first;});
        string out;
        for(int i=0;i<top;i++){
            auto [score,index]=results[i];
            if(i) out+=",";
            out+="{\"index\":"+to_string(index)+",\"relevance_score\":"+to_string(score);
            if(flag(req,"return_documents",true))
                out+=",\"document\":{\"text\":"+json_quote(text(element(docs,index)))+"}";
            out+="}";
        }
        client.respond("{\"id\":\"rerank-"+to_string(Clock::now().time_since_epoch().count())+
            "\",\"model\":"+json_quote(model)+",\"results\":["+out+"],\"usage\":{\"total_tokens\":"+to_string(used)+"}}");
    }
};
