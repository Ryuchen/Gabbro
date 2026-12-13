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
  while (getchar()=='b'){
    double t=now();
    std::array<std::thread,8> pool;
    for (auto &worker:pool) worker=std::thread([t](){
      if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0))std::terminate();
      uint64_t x=1;
      while(now()-t<1.){
        for(int i=0;i<16384;i++) x=x*6364136223846793005ull+1;
        asm volatile("" : "+r"(x));
      }
    });
    for(auto &worker:pool)worker.join();
    printf("%.8f %.8f\n",t,now());fflush(stdout);
  }
}
