#pragma once
#include "settings.h"
#include "integrations.h"
#include <libxml/HTMLparser.h>
#include <libxml/xpath.h>

struct Search {
    string provider,base,key,backends,query;
    int count=5;
    Search(Http& c,NativeState& state,const Integrations& links){
        auto doc=c.parse();
        bool test=c.path=="/admin/api/web-search/test";
        auto config=test?doc.get():get(get(state.data.get(),"global"),"integrations");
        string prefix=test?"":"web_search_";
        provider=text_field(config,prefix+"provider",links.search?"searxng":"ddgs");
        base=text_field(config,prefix+"searxng_url");
        if(base.empty() && links.search) base=loopback(links.search);
        key=text_field(config,prefix+"brave_api_key");
        backends=text_field(config,prefix+"ddgs_backends");
        query=test?"Gabbro web search connectivity check":text_field(doc.get(),"query");
        count=integer(config,prefix+"max_results",5,1,10);
        if(query.empty() || query.size()>1024) throw invalid_argument("Invalid search query");
        if(base.ends_with('/')) base.pop_back();
        if(provider=="searxng" && !base.empty()){
            if(base.starts_with("http://127.0.0.1:") || base.starts_with("http://localhost:")){
                string port=base.substr(base.rfind(':')+1);
                int n;
                auto last=port.data()+port.size();
                auto parsed=from_chars(port.data(),last,n);
                if(parsed.ec!=errc{} || parsed.ptr!=last || n<1024 || n>65535 || n==state.port)
                    throw invalid_argument("Invalid local SearXNG port");
                base=loopback(n);
            }else if(!base.starts_with("https://") || !links.hosts.contains(base.substr(8)))
                throw invalid_argument("Expected loopback SearXNG or a configured HTTPS host");
        }
    }
    static string fail(const string& code,const string& msg){
        return "{\"ok\":false,\"results\":[],\"error\":{\"code\":"+json_quote(code)+",\"message\":"+json_quote(msg)+"}}";
    }
    static void append(J list,const string& url,const string& title,const string& snippet){
        if(!url.starts_with("https://") && !url.starts_with("http://")) return;
        add_json(list,"{\"title\":"+json_quote(title)+",\"url\":"+json_quote(url)+",\"snippet\":"+json_quote(snippet)+"}");
    }
    void duck(J list) const {
        Transfer t;
        t.fetch("https://html.duckduckgo.com/html/?q="+encode_url(query),"");
        auto doc=unique_ptr<xmlDoc,decltype(&xmlFreeDoc)>(htmlReadMemory(t.body.data(),int(t.body.size()),nullptr,"UTF-8",
            HTML_PARSE_NONET|HTML_PARSE_NOERROR|HTML_PARSE_NOWARNING),xmlFreeDoc);
        if(!doc) throw runtime_error("Search response was not HTML");
        auto ctx=unique_ptr<xmlXPathContext,decltype(&xmlXPathFreeContext)>(xmlXPathNewContext(doc.get()),xmlXPathFreeContext);
        if(!ctx) throw runtime_error("Cannot parse search results");
        auto select=[&](const char* xpath){
            return unique_ptr<xmlXPathObject,decltype(&xmlXPathFreeObject)>(
                xmlXPathEvalExpression(BAD_CAST xpath,ctx.get()),xmlXPathFreeObject);
        };
        auto read=[&](const char* xpath){
            auto obj=select(xpath);
            return obj && obj->stringval?string(reinterpret_cast<char*>(obj->stringval)):"";
        };
        auto links=select("//a[contains(@class,'result__a')]");
        if(!links || !links->nodesetval || !links->nodesetval->nodeNr) throw runtime_error("No DuckDuckGo results returned");
        for(int i=0;i<links->nodesetval->nodeNr && int(length(list))<count;i++){
            ctx->node=links->nodesetval->nodeTab[i];
            auto url=read("string(@href)");
            auto at=url.find("uddg=");
            if(at!=string::npos){
                auto encoded=url.substr(at+5);encoded=encoded.substr(0,encoded.find('&'));
                unique_ptr<char,decltype(&curl_free)> decoded(curl_easy_unescape(nullptr,encoded.c_str(),0,nullptr),curl_free);
                if(!decoded) continue;
                url=decoded.get();
            }
            append(list,url,read("normalize-space(.)"),read("normalize-space(ancestor::div[contains(@class,'result__body')][1]//*[contains(@class,'result__snippet')])"));
        }
    }
    string run() const {
        auto items=own(json_object_new_array());
        try{
            if(provider=="searxng" || provider=="brave"){
                bool brave=provider=="brave";
                if((brave && key.empty()) || (!brave && base.empty())) return fail("missing_api_key","Configure the selected search provider");
                string response;
                if(brave){
                    Transfer t;
                    t.fetch("https://api.search.brave.com/res/v1/web/search?q="+encode_url(query)+"&count="+to_string(count),
                        key,"","X-Subscription-Token: ");
                    response=std::move(t.body);
                }else response=Remote(base+"/search?format=json&q="+encode_url(query)).body;
                auto doc=own(json_tokener_parse(response.c_str()));
                auto rows=get(brave?get(doc.get(),"web"):doc.get(),"results");
                if(!json_object_is_type(rows,json_type_array)) throw runtime_error("Invalid provider response");
                for(size_t i=0;i<length(rows) && int(length(items.get()))<count;i++){
                    auto row=element(rows,i);
                    append(items.get(),text_field(row,"url"),text_field(row,"title"),text_field(row,brave?"description":"content"));
                }
            }else if(provider=="ddgs" || provider=="duckduckgo" || provider=="ddgs_custom"){
                if(provider=="ddgs_custom" && backends.empty()) return fail("missing_api_key","Choose a search backend");
                if(provider=="ddgs_custom" && backends!="duckduckgo") return fail("provider_unavailable","Only the native DuckDuckGo backend is available");
                duck(items.get());
            }else return fail("invalid_provider","Unknown provider");
        }catch(const exception& e){return fail("provider_unavailable",e.what());}
        return "{\"ok\":true,\"provider\":"+json_quote(provider)+",\"results\":"+dump(items.get())+"}";
    }
};
