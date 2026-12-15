#include <mach/mach_time.h>
#include "decode.h"
#include "host.h"
#include <sys/resource.h>
#include <libproc.h>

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

int main(int argc,char** argv){
    bool reference=argc==5 && string_view(argv[4])=="--reference";
    if(argc!=4 && !reference){
        cerr<<"Usage: profile-decode MODEL PROMPT_LENGTH STEPS [--reference]\n";
        return 2;
    }
    int length=stoi(argv[2]),steps=stoi(argv[3]);
    if(length<2 || length>32768 || steps<1 || steps>1024) return 2;
    configure_mlx();
    studio_host();
    gpu_install();
    Weights w(argv[1]);
    vector<int> prompt(length);
    for(int i=0;i<length;i++) prompt[i]=1000+i%1024;
    Session s(w);
    s.prompt_length=length;
    for(int i=0;i<length-1;i+=2048)
        mx::eval(s.forward({prompt.begin()+i,prompt.begin()+min(length-1,i+2048)}));
    int token=mx::argmax(s.predict(s.forward({prompt.back()}),w.root)).item<int>();
    mx::set_cache_limit(min(MemoryBudget::current().remaining(),size_t(1280)<<20));
    for(auto& table:{&w.arrays,&w.prepared}) for(auto& [key,v]:*table){
        if(!v.is_available() || key.find(".packed_hc.")!=string::npos) continue;
        size_t bytes=v.nbytes();
        if(key.find(".switch_mlp.")!=string::npos) bytes=bytes*8/256;
        if(key.find(".embed_tokens.")!=string::npos) bytes/=v.shape(0);
        gpu_weight(v.buffer().ptr(),v.offset(),bytes,key.c_str());
    }
    mach_timebase_info_data_t clock;
    mach_timebase_info(&clock);
    for(int i=-4;i<steps;i++){
        gpu_mark(max(0,i+1));
        auto before=usage();
        auto start=Clock::now();
        auto hidden=s.forward({token});
        auto built=seconds(start);
        token=reference ? mx::argmax(s.predict(hidden,w.root)).item<int>()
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
