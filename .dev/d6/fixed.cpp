#include <chrono>
#include <cstdio>
#include <thread>
#include <array>
#include <pthread/qos.h>
#include <mach/mach_time.h>
#include <cstdint>
static double now(){
  static double mult=[](){mach_timebase_info_data_t t; mach_timebase_info(&t);return 1e-9*t.numer/t.denom;}();
  return mach_absolute_time()*mult;
}
int main(){
  int ch; while ((ch=getchar())!=EOF){
    int n=ch=='4'?4:(ch=='t'?1:8);
    double t=now();
    std::array<std::thread,8> pool;
    for (int i=0;i<n;++i) pool[i]=std::thread([ch,n](){
      if (pthread_set_qos_class_self_np(ch=='l'?QOS_CLASS_BACKGROUND:QOS_CLASS_USER_INITIATED,0))std::terminate();
      uint64_t x=1;
      for(int j=0;j<(ch=='t'?40000:320000/n);++j){
        for(int i=0;i<16384;i++) x=x*6364136223846793005ull+1;
        asm volatile("" : "+r"(x));
      }
    });
    for(int i=0;i<n;i++)pool[i].join();
    printf("%.8f %.8f\n",t,now());fflush(stdout);
  }
}
