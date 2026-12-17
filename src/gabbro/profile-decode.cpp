#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>
#include "decode.h"
#include "host.h"
#include <sys/resource.h>
#include <libproc.h>
#include <sys/mman.h>
#include <set>

extern "C" void gpu_install();
extern "C" void gpu_mark(int);
extern "C" void gpu_flush();
extern "C" void gpu_weight(const void*,size_t,size_t,const char*);

static rusage_info_v6 usage(){
    rusage_info_v6 info{};
    if(proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&info)))
        throw runtime_error("Cannot read process counters");
    return info;
}

// IOReport exposes the AMC counters without public C declarations in the macOS SDK.
extern "C" {
CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t);
CFTypeRef IOReportCreateSubscription(CFAllocatorRef,CFDictionaryRef,CFDictionaryRef*,uint64_t,CFTypeRef);
CFDictionaryRef IOReportCreateSamples(CFTypeRef,CFDictionaryRef,CFTypeRef);
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef,int);
}

struct DramCounters {
    using Handle=unique_ptr<const void,decltype(&CFRelease)>;
    Handle channels{IOReportCopyChannelsInGroup(CFSTR("AMC Stats"),CFSTR("Perf Counters"),0,0,0),CFRelease};
    Handle subscription{nullptr,CFRelease};
    Handle selected{nullptr,CFRelease};

    DramCounters(){
        if(!channels) throw runtime_error("AMC counters unavailable");
        CFDictionaryRef active=nullptr;
        subscription.reset(IOReportCreateSubscription(nullptr,static_cast<CFDictionaryRef>(channels.get()),&active,0,nullptr));
        selected.reset(active);
        if(!subscription || !selected) throw runtime_error("Cannot subscribe to AMC counters");
    }

    array<int64_t,4> sample() const {
        Handle data{IOReportCreateSamples(subscription.get(),static_cast<CFDictionaryRef>(selected.get()),nullptr),CFRelease};
        if(!data) throw runtime_error("Cannot sample AMC counters");
        auto list=static_cast<CFArrayRef>(CFDictionaryGetValue(static_cast<CFDictionaryRef>(data.get()),CFSTR("IOReportChannels")));
        if(!list) throw runtime_error("Missing AMC channels");
        const CFStringRef keys[]={CFSTR("DCS RD"),CFSTR("DCS WR"),CFSTR("GFX DCS RD"),CFSTR("GFX DCS WR")};
        array<int64_t,4> values{};
        unsigned found=0;
        for(CFIndex i=0;i<CFArrayGetCount(list);i++){
            auto channel=static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list,i));
            auto name=IOReportChannelGetChannelName(channel);
            for(unsigned k=0;k<values.size();k++){
                if(!name || !CFEqual(name,keys[k])) continue;
                auto unit=IOReportChannelGetUnitLabel(channel);
                if(!unit || !CFEqual(unit,CFSTR("B"))) throw runtime_error("Expected DCS byte counters");
                values[k]=IOReportSimpleGetIntegerValue(channel,0);
                found|=1u<<k;
            }
        }
        if(found!=15) throw runtime_error("Incomplete DCS counters");
        return values;
    }
};

static void profile_projections(const Weights& w){
    DramCounters counters;
    const auto now=[](){return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);};
    for(string suffix:{"lm_head","self_attn.q_proj","self_attn.o_proj",
                       "linear_attn.in_proj_qkv","linear_attn.in_proj_z","linear_attn.out_proj"}){
        vector<string> names;
        if(suffix=="lm_head") names.push_back(w.head);
        else for(int i=0;i<40;i++){
            string key=w.root+"layers."+to_string(i)+"."+suffix;
            if(w.formats.contains(key)) names.push_back(key);
        }
        if(names.empty()) throw runtime_error("Missing projection "+suffix);
        const auto& first=names.front();
        int width=w.at(first+".scales").shape(1)*w.formats.at(first).first;
        for(int n=1;n<=4;n++){
            vector<float> values(n*width);
            for(size_t i=0;i<values.size();i++) values[i]=float(int(i%113)-56)/64;
            A x(values.begin(),{n,width},gbr::float16);
            auto sweep=[&](){
                vector<A> results;
                for(auto& key:names) results.push_back(native::project(w,key,x));
                gbr::eval(results);
                return results;
            };
            auto actual=sweep();
            for(int i=0;i<n;i++){
                auto input=rows(x,i,i+1);
                for(size_t j=0;j<names.size();j++){
                    auto single=native::project(w,names[j],input);
                    gbr::eval(single);
                    if(memcmp(single.data<uint16_t>(),actual[j].data<uint16_t>()+i*single.size(),single.nbytes()))
                        throw runtime_error("Projection differs from single-row decode at "+names[j]);
                }
            }
            auto initial=counters.sample();
            auto before=usage();
            auto start=now();
            unsigned count=0;
            do{
                sweep();
                count++;
            }while(now()-start<1000000000ULL);
            auto end=now();
            auto after=usage();
            auto final=counters.sample();
            cout<<"projection\t"<<suffix<<'\t'<<n<<'\t'<<names.size()<<'\t'<<count<<'\t'<<start<<'\t'<<end
                <<'\t'<<after.ri_diskio_bytesread-before.ri_diskio_bytesread;
            for(size_t i=0;i<initial.size();i++){
                if(final[i]<initial[i]) throw runtime_error("DCS counter reset");
                cout<<'\t'<<final[i]-initial[i];
            }
            cout<<endl;
        }
    }
}

static void audit_cache(const Session& s){
    struct Bytes {size_t logical=0,allocated=0,resident=0;};
    map<string,Bytes> totals;
    set<MTL::Buffer*> seen;
    const auto page=size_t(getpagesize());
    auto add=[&](const char* name,const optional<A>& tensor){
        if(!tensor) return;
        gbr::eval(*tensor);
        auto& b=totals[name];
        b.logical+=tensor->nbytes();
        auto buf=tensor->buffer().metal();
        if(!seen.insert(buf).second) return;
        b.allocated+=buf->allocatedSize();
        auto start=reinterpret_cast<uintptr_t>(buf->contents());
        auto first=start-start%page;
        auto end=start+buf->length();
        vector<char> pages((end-first+page-1)/page);
        if(mincore(reinterpret_cast<char*>(first),end-first,pages.data())) throw runtime_error("mincore failed");
        for(size_t i=0;i<pages.size();i++) if(pages[i]&MINCORE_INCORE)
            b.resident+=min(end,first+(i+1)*page)-max(start,first+i*page);
    };
    for(auto& c:s.layers){
        add("kv",c.keys);add("kv",c.values);add("index",c.index);
        add("gdn",c.state);add("gdn",c.conv);
    }
    for(auto& [name,b]:totals)
        cout<<"cache "<<s.offset<<" "<<name<<" "<<b.logical<<" "<<b.allocated<<" "<<b.resident<<endl;
    cout<<"process "<<usage().ri_phys_footprint<<" "<<gbr::get_active_memory()<<" "
        <<gbr::get_cache_memory()<<" "<<gbr::get_peak_memory()<<endl;
}

static int profile_cache(const Weights& w,int length,int steps,bool packed,int depth=0,bool replay=false,bool supplied=false){
    if(length<2 || steps<2 || steps>8192 || length>w.context-steps) return 2;
    auto read_ids=[](int count){
        vector<int> ids(count);
        for(auto& id:ids)
            if(!(cin>>id) || id<0 || id>=248320) throw invalid_argument("Expected token IDs on stdin");
        return ids;
    };
    vector<int> prompt(length);
    if(supplied) prompt=read_ids(length);
    else for(int i=0;i<length;i++) prompt[i]=1000+i%1024;
    auto reference=read_ids(depth || replay?steps:0);
    if(supplied && (cin>>ws).peek()!=EOF) throw invalid_argument("Extra token IDs");
    Session s(w);
    s.prompt_length=length;
    s.packed_kv=packed;
    DramCounters dram;
    mach_timebase_info_data_t clock;
    mach_timebase_info(&clock);
    auto measure=[&](const char* phase,int count,auto run){
        auto start=usage();
        auto a=dram.sample();
        auto t=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
        run();
        auto u=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
        auto b=dram.sample();
        auto end=usage();
        cout<<phase<<" "<<count<<" "<<t<<" "<<u<<" "<<(b[0]+b[1]-a[0]-a[1])
            <<" "<<(b[2]+b[3]-a[2]-a[3])<<" "<<end.ri_energy_nj-start.ri_energy_nj
            <<" "<<(end.ri_user_time+end.ri_system_time-start.ri_user_time-start.ri_system_time)*double(clock.numer)/clock.denom/1e6
            <<" "<<end.ri_diskio_bytesread-start.ri_diskio_bytesread<<endl;
    };
    vector<int> ids(steps);
    measure("prefill",length,[&]{
        for(int i=0;i<length-1;i+=2048){
#ifdef PROFILE_METAL
            gbr::metal::begin_step(-1-i/2048,i==2048 || i/2048==length/4096 || i+2048>=length-1);
#endif
            MemoryBudget::current().check("Prefill");
            gbr::eval(s.forward({prompt.begin()+i,prompt.begin()+min(length-1,i+2048)}));
#ifdef PROFILE_METAL
            gbr::metal::resolveTimes();
#endif
            if(s.offset%16384==0) cerr<<"prefilled "<<s.offset<<endl;
        }
        ids[0]=Sampling{}.sample(s.predict(s.forward({prompt.back()}),w.root));
    });
    audit_cache(s);
    gbr::set_cache_limit(min(MemoryBudget::current().remaining(),size_t(1280)<<20));
    measure("decode",steps-1,[&]{
        if(depth && ids[0]!=reference[0]) throw runtime_error("Oracle prefill mismatch");
        for(int i=1;i<steps;){
#ifdef PROFILE_METAL
            gbr::metal::begin_step(i,i==1 || i%512==255);
#endif
            MemoryBudget::current().check("Decode");
            int width=1+native::verification_depth(s.offset,min(depth,steps-i-1));
            vector<int> input{replay?reference[i-1]:ids[i-1]};
            if(width>1) input.insert(input.end(),reference.begin()+i,reference.begin()+i+width-1);
            int prev=s.prev,older=s.older;
            auto tokens=native::Head::get(w).run(w,s.forward(input,width>1));
            for(int j=0;j<width;j++){
                ids[i+j]=tokens[j];
                if(depth && ids[i+j]!=reference[i+j])
                    throw runtime_error("Oracle divergence at token "+to_string(i+j+1));
            }
            if(width>1) s.settle(input,width,prev,older);
#ifdef PROFILE_METAL
            gbr::metal::resolveTimes();
#endif
            i+=width;
        }
    });
    audit_cache(s);
    if(replay) cout<<"matches "<<inner_product(ids.begin(),ids.end(),reference.begin(),0,plus<int>{},equal_to<int>{})<<endl;
    cout<<"ids";
    for(auto id:ids) cout<<" "<<id;
    cout<<endl;
    return 0;
}

int main(int argc,char** argv){
#ifdef PROFILE_METAL
    gpu_install();
#endif
    if(argc==3 && string_view(argv[2])=="--projections"){
        studio_host();
        profile_projections(Weights(argv[1]));
        return 0;
    }
    if(argc==5 && (string_view(argv[2])=="--kv" || string_view(argv[2])=="--kv8")){
        studio_host();
        return profile_cache(Weights(argv[1]),stoi(argv[3]),stoi(argv[4]),string_view(argv[2])=="--kv8");
    }
    if(argc==5 && (string_view(argv[2])=="--prompt" || string_view(argv[2])=="--replay")){
        studio_host();
        return profile_cache(Weights(argv[1]),stoi(argv[3]),stoi(argv[4]),false,0,string_view(argv[2])=="--replay",true);
    }
    if(argc==5 && string_view(argv[2])=="--kv8-replay"){
        studio_host();
        return profile_cache(Weights(argv[1]),stoi(argv[3]),stoi(argv[4]),true,0,true);
    }
    if(argc==6 && string_view(argv[2])=="--oracle"){
        int depth=stoi(argv[5]);
        if(depth<1 || depth>3) return 2;
        studio_host();
        return profile_cache(Weights(argv[1]),stoi(argv[3]),stoi(argv[4]),false,depth);
    }
    bool reference=argc==5 && string_view(argv[4])=="--reference";
    if(argc!=4 && !reference){
        cerr<<"Usage: profile-decode MODEL PROMPT_LENGTH STEPS [--reference] | MODEL --prompt|--replay|--kv|--kv8|--kv8-replay PROMPT_LENGTH OUTPUTS | MODEL --oracle PROMPT_LENGTH OUTPUTS DEPTH | MODEL --projections\n";
        return 2;
    }
    int length=stoi(argv[2]),steps=stoi(argv[3]);
    if(length<2 || length>32768 || steps<1 || steps>1024) return 2;
    Sampling sampler;
    studio_host();
#ifndef PROFILE_METAL
    gpu_install();
#endif
    Weights w(argv[1]);
    vector<int> prompt(length);
    for(int i=0;i<length;i++) prompt[i]=1000+i%1024;
    Session s(w);
    s.prompt_length=length;
    for(int i=0;i<length-1;i+=2048)
        gbr::eval(s.forward({prompt.begin()+i,prompt.begin()+min(length-1,i+2048)}));
    int token=sampler.sample(s.predict(s.forward({prompt.back()}),w.root));
    gbr::set_cache_limit(min(MemoryBudget::current().remaining(),size_t(1280)<<20));
    for(auto& table:{&w.arrays,&w.prepared}) for(auto& [key,v]:*table){
        if(v.has_primitive() || key.find(".packed_hc.")!=string::npos || key.find(".in_proj_packed.")!=string::npos) continue;
        size_t bytes=v.nbytes();
        if(key.find(".switch_mlp.")!=string::npos) bytes=bytes*8/256;
        if(key.find(".embed_tokens.")!=string::npos) bytes/=v.shape(0);
        gpu_weight(v.buffer().metal(),v.offset(),bytes,key.c_str());
    }
    mach_timebase_info_data_t clock;
    mach_timebase_info(&clock);
    for(int i=-4;i<steps;i++){
        gpu_mark(max(0,i+1));
        auto before=usage();
        auto start=Clock::now();
        auto hidden=s.forward({token});
        auto built=seconds(start);
        token=reference ? sampler.sample(s.predict(hidden,w.root))
                        : native::Head::get(w).run(w,hidden)[0];
        auto elapsed=seconds(start);
        auto after=usage();
        gpu_mark(0);
        if(i>=0) cout<<"step\t"<<i+1<<'\t'<<token<<'\t'<<elapsed*1000<<'\t'<<built*1000
            <<'\t'<<after.ri_phys_footprint<<'\t'<<after.ri_diskio_bytesread-before.ri_diskio_bytesread
            <<'\t'<<(after.ri_energy_nj-before.ri_energy_nj)/1e6
            <<'\t'<<((after.ri_user_time+after.ri_system_time)-(before.ri_user_time+before.ri_system_time))*double(clock.numer)/clock.denom/1e6<<'\n';
    }
    gpu_flush();
}
