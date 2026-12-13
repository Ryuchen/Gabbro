#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#import <mach/mach_time.h>
#include <mutex>
#import <objc/runtime.h>
#include <string>
#include <unordered_map>
#include <vector>

// The process is an isolated MLX benchmark. Only record metadata and completion
// timestamps for command buffers created here, never tensor data.
struct Row {
  int phase;
  double host, start, end;
  std::string names;
};
static std::mutex lock;
static std::vector<Row> rows;
static std::atomic<int> phase(0), pending(0);
static thread_local std::string names;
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
    auto entry = std::make_shared<Row>(Row{tag, now(), 0, 0, std::move(names)});
    names.clear();
    pending++;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
      entry->start = b.GPUStartTime;
      entry->end = b.GPUEndTime;
      std::lock_guard<std::mutex> g(lock);
      rows.emplace_back(std::move(*entry));
      pending--;
    }];
  } else
    names.clear();
  origCommit(cb, cmd);
}
extern "C" double gpu_now() { return now(); }
extern "C" void gpu_mark(int tag) { phase.store(tag); }
extern "C" int gpu_flush(const char *file) {
  std::lock_guard<std::mutex> g(lock);
  if (pending.load())
    return pending.load();
  FILE *fp = fopen(file, "a");
  if (!fp)
    return -1;
  for (auto &r : rows)
    fprintf(fp, "%d\t%.9f\t%.9f\t%.9f\t%s\n", r.phase, r.host, r.start, r.end,
            r.names.c_str());
  fclose(fp);
  rows.clear();
  return 0;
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
    origSet = (decltype(origSet))method_setImplementation(enc, (IMP)setPSO);
    origCommit =
        (decltype(origCommit))method_setImplementation(cb, (IMP)commit);
  }
}
