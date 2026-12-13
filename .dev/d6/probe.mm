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
  double done;
};
static std::mutex lock;
static std::vector<Row> rows;
static std::atomic<int> phase(0), pending(0);
static double now() {
  static double mult = []() {
    mach_timebase_info_data_t t;
    mach_timebase_info(&t);
    return 1e-9 * t.numer / t.denom;
  }();
  return mach_absolute_time() * mult;
}
static void (*origCommit)(id, SEL);
static void commit(id<MTLCommandBuffer> cb, SEL cmd) {
  int tag = phase.load();
  if (tag) {
    auto entry = std::make_shared<Row>(Row{tag, now(), 0, 0, 0});

    pending++;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
      entry->done = now();
      entry->start = b.GPUStartTime;
      entry->end = b.GPUEndTime;
      std::lock_guard<std::mutex> g(lock);
      rows.emplace_back(std::move(*entry));
      pending--;
    }];
  }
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
    fprintf(fp, "%d\t%.9f\t%.9f\t%.9f\t%.9f\n", r.phase, r.host, r.start, r.end,
            r.done);
  fclose(fp);
  rows.clear();
  return 0;
}
extern "C" void gpu_install() {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLCommandBuffer> b = [q commandBuffer];
    Method cb = class_getInstanceMethod(object_getClass(b), @selector(commit));
    origCommit =
        (decltype(origCommit))method_setImplementation(cb, (IMP)commit);
  }
}
