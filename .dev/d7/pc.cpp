#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <unistd.h>
#include <dlfcn.h>
#include <atomic>
#include <thread>
#include <vector>
#include <cstdio>
#include <cstring>
struct Point {double t; int state; uintptr_t pc;};
static std::vector<Point> samples;
static std::thread task;
static std::atomic<bool> quit;
static std::atomic<thread_t> target;
static double clock_time(){
  static double ratio=[](){mach_timebase_info_data_t t; mach_timebase_info(&t);return 1e-9*t.numer/t.denom;}();
  return mach_absolute_time()*ratio;
}
static void drive(){
  unsigned r=51452;
  while (!quit.load()){
    r=r*1664525u+1013904223u;
    usleep(240+(r>>16)%380);
    auto thread=target.load();
    if (!thread) continue;
    thread_basic_info_data_t info;
    mach_msg_type_number_t size=THREAD_BASIC_INFO_COUNT;
    if(thread_info(thread,THREAD_BASIC_INFO,(thread_info_t)&info,&size)!=KERN_SUCCESS)continue;
    double t=clock_time();
    uintptr_t pc=0;
    if(info.run_state==TH_STATE_RUNNING){
      arm_thread_state64_t st;
      size=ARM_THREAD_STATE64_COUNT;
      if(thread_get_state(thread,ARM_THREAD_STATE64,(thread_state_t)&st,&size)==KERN_SUCCESS)
        pc=arm_thread_state64_get_pc(st);
    }
    samples.push_back({t,info.run_state,pc});
  }
}
extern "C" void watch_start(){samples.clear();samples.reserve(30000);quit=false;task=std::thread(drive);}
extern "C" void watch_mark(int yes){target.store(yes?pthread_mach_thread_np(pthread_self()):0);}
extern "C" int watch_stop(int tag,const char* path){
  quit=true;task.join();target=0;
  auto f=fopen(path,"a");if(!f)return -1;
  for(auto p:samples){
    Dl_info d{};
    if(p.pc)dladdr((void*)p.pc,&d);
    auto name=d.dli_fname?strrchr(d.dli_fname,'/'):nullptr;
    fprintf(f,"%d\t%.9f\t%d\t%s\t%.110s\n",tag,p.t,p.state,name?name+1:"-",d.dli_sname?d.dli_sname:"-");
  }
  fclose(f);
  return samples.size();
}
