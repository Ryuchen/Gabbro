#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <stdio.h>
int main() {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    printf("%s\n", d.name.UTF8String);
    printf(
        "sample at dispatch %d stage %d\n",
        [d supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary],
        [d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]);
    for (id<MTLCounterSet> s in d.counterSets) {
      printf("%s: ", s.name.UTF8String);
      for (id<MTLCounter> c in s.counters) {
        printf("%s ", c.name.UTF8String);
      }
      puts("");
    }
    id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLCommandBuffer> b = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
    printf("%s %s\n", object_getClassName(b), object_getClassName(e));
    [e endEncoding];
  }
}
