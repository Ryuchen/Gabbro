#include <condition_variable>
#include <memory>
#include <map>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#import <mach/mach_time.h>
#include <mutex>
#import <objc/runtime.h>
#include <string>
#include <unordered_map>
#include <vector>

// The process is an isolated Metal benchmark. Only record metadata and completion
// timestamps for command buffers created here, never tensor data.
struct Row {
  int phase;
  double host, start, end;
  std::string names;
  size_t bytes;
};
static std::mutex lock;
static std::vector<Row> rows;
static std::atomic<int> phase(0), pending(0);
static thread_local std::string names;
static thread_local size_t traffic;
static std::condition_variable done;
static std::unordered_map<uintptr_t, std::string> labels;
static double now() {
  static double mult = []() {
    mach_timebase_info_data_t t;
    mach_timebase_info(&t);
    return 1e-9 * t.numer / t.denom;
  }();
  return mach_absolute_time() * mult;
}
typedef id Creator(id, SEL, id, NSError **)
    __attribute__((ns_returns_retained));
static Creator *create;
typedef id DescCreator(id, SEL, id, MTLPipelineOption,
                       MTLComputePipelineReflection **, NSError **)
    __attribute__((ns_returns_retained));
static DescCreator *createDesc;
static id note(id obj, id<MTLFunction> f) {
  if (obj && f.name) {
    std::lock_guard<std::mutex> g(lock);
    labels[(uintptr_t)(__bridge void *)obj] = f.name.UTF8String;
  }
  return obj;
}
static id createPSO(id dev, SEL cmd, id<MTLFunction> f, NSError **err)
    __attribute__((ns_returns_retained));
static id createPSO(id dev, SEL cmd, id<MTLFunction> f, NSError **err) {
  return note(create(dev, cmd, f, err), f);
}
static id createDescPSO(id dev, SEL cmd, MTLComputePipelineDescriptor *desc,
                        MTLPipelineOption opt,
                        MTLComputePipelineReflection **ref, NSError **err)
    __attribute__((ns_returns_retained));
static id createDescPSO(id dev, SEL cmd, MTLComputePipelineDescriptor *desc,
                        MTLPipelineOption opt,
                        MTLComputePipelineReflection **ref, NSError **err) {
  return note(createDesc(dev, cmd, desc, opt, ref, err), desc.computeFunction);
}
static void (*origCommit)(id, SEL);
static void (*origSet)(id, SEL, id);
static void setPSO(id enc, SEL cmd, id<MTLComputePipelineState> p) {
  if (phase.load()) {
    auto key = (uintptr_t)(__bridge void *)p;
    std::lock_guard<std::mutex> g(lock);
    if (!labels.count(key))
      labels[key] = p.label.UTF8String ?: "?";
    if (!names.empty())
      names.push_back('|');
    names += labels[key];
  }
  origSet(enc, cmd, p);
}
static void commit(id<MTLCommandBuffer> cb, SEL cmd) {
  int tag = phase.load();
  if (tag) {
    auto entry = std::make_shared<Row>(Row{tag, now(), 0, 0, std::move(names),traffic});
    names.clear();
    traffic=0;
    pending++;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
      entry->start = b.GPUStartTime;
      entry->end = b.GPUEndTime;
      std::lock_guard<std::mutex> g(lock);
      rows.emplace_back(std::move(*entry));
      pending--;
      done.notify_all();
    }];
  } else {
    names.clear();
    traffic=0;
  }
  origCommit(cb, cmd);
}
static std::map<std::pair<const void*,size_t>,std::pair<size_t,std::string>> weights;
extern "C" void gpu_weight(const void* ptr,size_t offset,size_t bytes,const char* name){
    weights[{ptr,offset}]={bytes,name};
}
static void (*origBuffer)(id,SEL,id,NSUInteger,NSUInteger);
static void bindBuffer(id enc,SEL cmd,id buffer,NSUInteger offset,NSUInteger index){
    if(phase.load()){
        auto it=weights.find({(__bridge const void*)buffer,offset});
        if(it!=weights.end()){
            traffic+=it->second.first;
            names+=":"+it->second.second;
        }
    }
    origBuffer(enc,cmd,buffer,offset,index);
}
extern "C" void gpu_mark(int tag){ phase.store(tag); }
extern "C" void gpu_flush(){
    std::unique_lock<std::mutex> g(lock);
    done.wait(g,[]{return pending.load()==0;});
    for(auto& r:rows)
        printf("buffer\t%d\t%.9f\t%.9f\t%.9f\t%zu\t%s\n",r.phase,r.host,r.start,r.end,r.bytes,r.names.c_str());
}
extern "C" void gpu_install() {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLCommandBuffer> b = [q commandBuffer];
    id<MTLComputeCommandEncoder> e =
        [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    Method enc = class_getInstanceMethod(object_getClass(e),
                                         @selector(setComputePipelineState:));
    Method cb = class_getInstanceMethod(object_getClass(b), @selector(commit));
    [e endEncoding];
    create = (decltype(create))method_setImplementation(
        class_getInstanceMethod(object_getClass(d), @selector
                                (newComputePipelineStateWithFunction:error:)),
        (IMP)createPSO);
    createDesc = (decltype(createDesc))method_setImplementation(
        class_getInstanceMethod(
            object_getClass(d), @selector
            (newComputePipelineStateWithDescriptor:options:reflection:error:)),
        (IMP)createDescPSO);
    origBuffer=(decltype(origBuffer))method_setImplementation(
        class_getInstanceMethod(object_getClass(e),@selector(setBuffer:offset:atIndex:)),(IMP)bindBuffer);
    origSet = (decltype(origSet))method_setImplementation(enc, (IMP)setPSO);
    origCommit =
        (decltype(origCommit))method_setImplementation(cb, (IMP)commit);
  }
}

extern "C" const char* kernelname(void* p){
    std::lock_guard<std::mutex> g(lock);
    auto it=labels.find((uintptr_t)p);
    return it==labels.end()?"unknown":it->second.c_str();
}
