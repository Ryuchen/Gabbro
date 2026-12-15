#pragma once
#include "maintenance.h"
#include "usage.h"

struct Catalogue {
    struct Item {
        string repo,name,created,updated;
        int64_t downloads=0,likes=0,score=0,size=0,params=0;
        string json() const {
            char bytes[64]{},count[64]{};
            if(size) snprintf(bytes,sizeof bytes,"%.2f GiB",size/1073741824.);
            if(params) snprintf(count,sizeof count,"%.2fB",params/1e9);
            return "{\"repo_id\":"+json_quote(repo)+",\"name\":"+json_quote(name)+",\"downloads\":"+to_string(downloads)+
                ",\"likes\":"+to_string(likes)+",\"trending_score\":"+to_string(score)+",\"size\":"+to_string(size)+
                ",\"params\":"+to_string(params)+",\"params_formatted\":"+json_quote(count)+",\"size_formatted\":"+json_quote(bytes)+
                ",\"created_at\":"+json_quote(created)+",\"updated_at\":"+json_quote(updated)+"}";
        }
    };
    map<string,string> params;
    string token;
    bool hf;
    static int64_t number(J row,const string& field){
        return json_object_get_int64(get(row,field));
    }
    int64_t input(string key,int64_t fallback){
        auto& text=params[key];
        if(text.empty()) return fallback;
        int64_t value;
        auto end=text.data()+text.size();
        auto result=from_chars(text.data(),end,value);
        if(result.ec!=errc{} || result.ptr!=end || value<0) throw invalid_argument("Invalid "+key);
        return value;
    }
    vector<Item> fetch(string order,bool recommend){
        auto q=params["q"];
        if(q.size()>256) throw invalid_argument("Search query too long");
        auto format=params["model_format"];
        if(format.empty()) format=params["mlx_only"]=="false"?"all":"mlx";
        if(format!="all" && format!="mlx" && format!="gguf") throw invalid_argument("Unknown model format");
        auto doc=own(json_object_new_object());
        J records;
        if(hf){
            string sort=order=="created"?"createdAt":order=="updated"?"lastModified":order=="trending"?"trendingScore":"downloads";
            string url=server_options.hf+"/api/models?limit=100&direction=-1&sort="+sort;
            if(format!="all") url+="&filter="+format;
            if(!q.empty()) url+="&search="+encode_url(q);
            for(auto field:{"safetensors","downloads","likes","createdAt","lastModified","trendingScore","gguf"})
                url+="&expand%5B%5D="+string(field);
            doc=Transfer::meta(url,token);
            records=doc.get();
        }else{
            Transfer api;
            string body="{\"PageSize\":100,\"Name\":"+json_quote(q)+(format=="mlx"?",\"Path\":\"mlx-community\"":"")+"}";
            api.fetch(server_options.ms+"/api/v1/models","",body);
            doc=own(json_tokener_parse(api.body.c_str()));
            auto data=get(doc.get(),"Data");
            records=get(data,"Models");
            if(!records) records=get(data,"models");
        }
        if(!json_object_is_type(records,json_type_array)) throw runtime_error("Unexpected provider response");
        vector<Item> result;
        for(size_t i=0;i<length(records);i++){
            auto row=element(records,i);
            Item m;
            if(hf){
                m.repo=text_field(row,"id");
                m.name=m.repo.substr(m.repo.find('/')+1);
                m.downloads=number(row,"downloads");m.likes=number(row,"likes");m.score=number(row,"trendingScore");
                m.created=text_field(row,"createdAt");m.updated=text_field(row,"lastModified");
                auto sizes=get(get(row,"safetensors"),"parameters");
                if(sizes && json_object_is_type(sizes,json_type_object)){
                    json_object_object_foreach(sizes,key,value){
                        string kind=key;
                        auto n=json_object_get_int64(value);
                        if(n<0 || n>(1LL<<48)) throw runtime_error("Invalid provider tensor count");
                        m.size+=n*(kind.ends_with("64")?8:kind.ends_with("32")?4:kind.ends_with("16")?2:1);
                        m.params+=n;
                    }
                }
                // Quantized tensors may be counted as logical parameters under U32.
                // The list API has no reliable packed byte count for these tensors.
                if(get(sizes,"U32")) m.size=0;
                if(!m.params) m.params=number(get(row,"gguf"),"total");
            }else{
                auto owner=text_field(row,"Path",text_field(row,"Owner"));
                if(format=="mlx" && owner!="mlx-community") continue;
                m.name=text_field(row,"Name");m.repo=owner+"/"+m.name;
                m.downloads=number(row,"Downloads");m.likes=number(row,"Likes");m.size=number(row,"StorageSize");
                m.created=History::local(number(row,"CreatedTime"),"%FT%T%z");
                m.updated=History::local(number(row,"LastUpdatedTime"),"%FT%T%z");
            }
            if(m.repo.empty() || m.name.empty()) continue;
            if(m.params<input("min_params",0) || m.params>input("max_params",INT64_MAX) ||
               m.size<input("min_size",0) || m.size>input("max_size",INT64_MAX)) continue;
            result.push_back(m);
        }
        stable_sort(result.begin(),result.end(),[&](const Item& a,const Item& b){
            if(order=="created") return a.created>b.created;
            if(order=="updated") return a.updated>b.updated;
            if(order=="downloads") return a.downloads>b.downloads;
            if(order=="most_params") return a.params>b.params;
            if(order=="least_params") return a.params<b.params;
            if(order=="smallest") return a.size<b.size;
            if(order=="largest") return a.size>b.size;
            return a.score>b.score;
        });
        auto limit=input("limit",recommend?20:100);
        if(limit<1 || limit>100) throw invalid_argument("Result limit must be 1 to 100");
        if(result.size()>size_t(limit)) result.resize(limit);
        return result;
    }
    static string rows(const vector<Item>& items){
        string out;
        for(auto& m:items) out+=(out.empty()?"":",")+m.json();
        return "["+out+"]";
    }
    string list(bool recommended){
        if(recommended){
            auto trending=fetch("trending",true);
            auto popular=fetch("downloads",true);
            return "{\"trending\":"+rows(trending)+",\"popular\":"+rows(popular)+"}";
        }
        auto order=params["sort"];
        if(params["sort_by_size"]=="true") order=params["sort_ascending"]=="true"?"smallest":"largest";
        auto items=fetch(order,false);
        return "{\"models\":"+rows(items)+",\"total\":"+to_string(items.size())+"}";
    }
    static bool remove(Http& c,Registry& models,Depot& depot,NativeState& state){
        const string prefix="/admin/api/hf/models/";
        if(c.method!="DELETE" || !c.path.starts_with(prefix)) return false;
        string name=c.path.substr(prefix.size());
        if(!component(name)) throw invalid_argument("Invalid model name");
        auto dir=depot.root/name;
        if(!models.paths.contains(name) || !fs::is_directory(dir) || fs::is_symlink(dir) ||
           !fs::equivalent(models.paths.at(name),dir) || !fs::is_regular_file(dir/"config.json")){
            c.error("Not a managed model directory","404 Not Found");return true;
        }
        if(models.active==name || models.primary==name || state.primary(models)==name || flag(state.settings(name),"is_pinned")){
            c.error("Unload and unpin the model and change the default before deleting","409 Conflict");return true;
        }
        auto stage=depot.root/(".deleting-"+uid());
        fs::rename(dir,stage);
        models.paths.erase(name);models.adapters.erase(name);
        NativeState::refresh(models,state.data.get());
        fs::remove_all(stage);
        c.respond(R"({"success":true,"message":"Model deleted"})");
        return true;
    }
};
