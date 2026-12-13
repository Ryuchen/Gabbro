#import <Foundation/Foundation.h>
#include <mach/mach_time.h>
#include <dlfcn.h>
#include <unistd.h>
int main(int argc,char **argv){
  @autoreleasepool {
    void *lib=dlopen("/usr/lib/libIOReport.dylib",RTLD_LOCAL|RTLD_LAZY);
    if(!lib)return 1;
    #define FUNC(v,t,name,...) t (*v)(__VA_ARGS__)=dlsym(lib,"IOReport" #name); if(!v)return 2;
    FUNC(copy,NSDictionary*,CopyChannelsInGroup,NSString*,NSString*,int,int,int)
    FUNC(sub,void*,CreateSubscription,void*,NSMutableDictionary*,NSMutableDictionary**,int,void*)
    FUNC(samples,NSDictionary*,CreateSamples,void*,NSMutableDictionary*,void*)
    FUNC(label,NSString*,ChannelGetChannelName,NSDictionary*)
    FUNC(states,int,StateGetCount,NSDictionary*)
    FUNC(state,NSString*,StateGetNameForIndex,NSDictionary*,int)
    FUNC(res,uint64_t,StateGetResidency,NSDictionary*,int)
    NSMutableDictionary *channels=[copy(@"GPU Stats",@"GPU Performance States",0,0,0) mutableCopy];
    if(!channels)return 3;
    NSMutableDictionary *out=nil;
    void *subscription=sub(NULL,channels,&out,0,NULL);
    if(!subscription)return 4;
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    for(int i=0;i<atoi(argv[1]);i++){
      @autoreleasepool {
        NSDictionary *s=samples(subscription,channels,NULL);
        double t=mach_absolute_time()*1.e-9*info.numer/info.denom;
        for(NSDictionary *ch in s[@"IOReportChannels"]){
          if(!i){printf("time,%s",[label(ch) UTF8String]);
          for(int k=0;k<states(ch);k++)printf(",%s",[state(ch,k) UTF8String]);
          printf("\n");}
          printf("%.9f,%s",t,[label(ch) UTF8String]);
          for(int k=0;k<states(ch);k++)printf(",%llu",res(ch,k));
          printf("\n");
        }
        fflush(stdout);
        if(s)CFRelease((CFTypeRef)s);
      }
      usleep(100000);
    }
  }
}
