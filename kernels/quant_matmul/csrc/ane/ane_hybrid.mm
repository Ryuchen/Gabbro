#include "ane/ane_hybrid.h"
#include "gabbro/binary_dir.h"

#import <Accelerate/Accelerate.h>
#import <dispatch/dispatch.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/utils.h"

namespace omlx::quant_matmul {
namespace {

using namespace mlx::core;

void load_ane_framework() {
  static const bool loaded = [] {
    return dlopen(
               "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
               "AppleNeuralEngine",
               RTLD_NOW | RTLD_LOCAL) != nullptr;
  }();
  if (!loaded) {
    throw std::runtime_error(
        "AppleNeuralEngine.framework could not be loaded.");
  }
}

// Opt-in persistent compile cache for private-ANE programs. The default
// (unset or any value other than exactly "1") keeps the historical
// temp-directory path that is deleted when the program unloads.
bool ane_compile_cache_enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("OMLX_QWEN35_ANE_COMPILE_CACHE");
    return value && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

NSString *ane_compile_cache_root_directory() {
  NSArray *roots = NSSearchPathForDirectoriesInDomains(
      NSCachesDirectory, NSUserDomainMask, YES);
  NSString *root = roots.firstObject ?: NSTemporaryDirectory();
  return [[[root stringByAppendingPathComponent:@"omlx"]
      stringByAppendingPathComponent:@"ane"]
      stringByAppendingPathComponent:@"v1"];
}

// ~/Library/Caches/omlx/ane/v1/<os-build>/<identifier>. The private ANE
// runtime keys its compiled-program cache by this descriptor content hash.
// oMLX only needs a matching cross-process lock; it must not assign this path
// as the in-memory model URL (#3124).
NSString *ane_compile_cache_lock_entry(NSString *identifier) {
  NSString *os_build =
      [[NSProcessInfo processInfo] operatingSystemVersionString];
  os_build =
      [os_build stringByReplacingOccurrencesOfString:@"/" withString:@"_"];
  os_build =
      [os_build stringByReplacingOccurrencesOfString:@":" withString:@"_"];
  return [[ane_compile_cache_root_directory()
      stringByAppendingPathComponent:os_build]
      stringByAppendingPathComponent:identifier];
}

std::string error_text(NSString *prefix, NSError *error);

// A suspended process holding the entry lock must not hang later loads of the
// same identifier forever. Acquisition is bounded: the lock is taken
// non-blocking and retried until the deadline, then the constructor throws so
// the caller fails open to the historical temp-directory path.
constexpr std::chrono::milliseconds kAneCacheLockTimeout{30000};
constexpr std::chrono::milliseconds kAneCacheLockRetry{50};

// One stable rendezvous file per cache entry, beside the entry directory.
// Never unlink this path while the process is running: a waiter may already
// hold the old inode open, and recreating the path would let a later process
// lock a different inode and enter the same staging directory concurrently.
NSString *ane_compile_cache_lock_path(NSString *entry_directory) {
  return [entry_directory stringByAppendingString:@".lock"];
}

class ScopedAneCacheLock {
public:
  explicit ScopedAneCacheLock(NSString *entry_directory) {
    NSString *parent = [entry_directory stringByDeletingLastPathComponent];
    NSError *error = nil;
    if (![[NSFileManager defaultManager]
            createDirectoryAtPath:parent
      withIntermediateDirectories:YES
                       attributes:nil
                            error:&error]) {
      throw std::runtime_error(
          error_text(@"ANE compile cache parent creation failed", error));
    }
    NSString *lock_path = ane_compile_cache_lock_path(entry_directory);
    fd_ = open(lock_path.fileSystemRepresentation, O_CREAT | O_RDWR, 0600);
    if (fd_ < 0) {
      throw std::runtime_error("ANE compile cache lock open failed.");
    }
    const auto deadline = std::chrono::steady_clock::now() + kAneCacheLockTimeout;
    for (;;) {
      if (flock(fd_, LOCK_EX | LOCK_NB) == 0) {
        return;
      }
      if (errno != EWOULDBLOCK && errno != EAGAIN) {
        break;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(kAneCacheLockRetry);
    }
    close(fd_);
    fd_ = -1;
    throw std::runtime_error("ANE compile cache lock acquisition timed out.");
  }


  ~ScopedAneCacheLock() {
    if (fd_ >= 0) {
      flock(fd_, LOCK_UN);
      close(fd_);
    }
  }

  ScopedAneCacheLock(const ScopedAneCacheLock &) = delete;
  ScopedAneCacheLock &operator=(const ScopedAneCacheLock &) = delete;

private:
  int fd_ = -1;
};

std::string error_text(NSString *prefix, NSError *error) {
  NSString *value =
      error ? [NSString stringWithFormat:@"%@: %@", prefix, error] : prefix;
  return std::string([value UTF8String]);
}

void remove_ane_staging_directory(NSString *directory,
                                  NSString *cache_lock_entry) noexcept {
  if (directory == nil) {
    return;
  }
  if (cache_lock_entry == nil) {
    [[NSFileManager defaultManager] removeItemAtPath:directory error:nil];
    return;
  }
  try {
    // Compile/load and cleanup mutate the same historical temp path. Keep
    // cleanup in the descriptor-hash lock domain used by cache-enabled loads.
    ScopedAneCacheLock cache_lock(cache_lock_entry);
    [[NSFileManager defaultManager] removeItemAtPath:directory error:nil];
  } catch (const std::exception &failure) {
    // Cleanup must not make model teardown fail. Leaving staging behind is
    // safer than deleting another process's in-progress compile inputs.
    NSLog(@"Gabbro: ANE compile cache cleanup deferred (%s)", failure.what());
  }
}

struct AneLoadResult {
  NSString *staging_directory;
  NSString *cache_lock_entry;
};

// Cache-first load for one private-ANE program. The in-memory model already
// derives its model URL and compiled-cache key from the descriptor content
// hash. Overriding that URL breaks the per-file bundle hash verification added
// by macOS 27, so both cache modes retain the historical temporary staging
// path. With caching enabled, compiledModelExists probes Apple's persistent
// cache directly; a hit skips materialization and compilation. A restored
// program whose load fails is purged and recompiled exactly once. oMLX owns
// only temporary MIL and weight inputs, deleting them on unload as before.
AneLoadResult
load_or_compile_ane_model(id model, NSString *identifier,
                          NSDictionary *execution_options, NSData *mil,
                          NSDictionary<NSString *, NSData *> *weight_files,
                          NSString *compile_what, NSString *load_what) {
  NSString *directory =
      [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
  NSString *cache_lock_entry = nil;
  bool restored = false;
  bool staged = false;
  std::unique_ptr<ScopedAneCacheLock> cache_lock;
  if (ane_compile_cache_enabled()) {
    try {
      cache_lock_entry = ane_compile_cache_lock_entry(identifier);
      // Hold the descriptor-hash lock from probe through load so a second
      // process compiling the same program waits instead of racing writes to
      // the framework-selected temporary staging path.
      cache_lock = std::make_unique<ScopedAneCacheLock>(cache_lock_entry);
      SEL exists_selector = @selector(compiledModelExists);
      restored = [model respondsToSelector:exists_selector] &&
                 ((BOOL (*)(id, SEL))objc_msgSend)(model, exists_selector);
      if (restored) {
        NSLog(@"Gabbro: ANE compile cache hit identifier=%@",
              identifier);
      } else {
        NSLog(@"Gabbro: ANE compile cache miss identifier=%@",
              identifier);
      }
    } catch (const std::exception &failure) {
      // Fail open: the cache only accelerates loads. An unusable root or
      // lock must degrade to the historical temp path, never fail the load.
      NSLog(@"Gabbro: ANE compile cache unavailable (%s), using a temporary "
            @"directory",
            failure.what());
      cache_lock.reset();
      cache_lock_entry = nil;
      restored = false;
    }
  }
  auto compile_fresh = [&]() {
    // Clear any stale or half-written entry first: a crash mid-compile can
    // leave incomplete staging inputs, and they must never be reused.
    [[NSFileManager defaultManager] removeItemAtPath:directory error:nil];
    NSString *weight_directory =
        [directory stringByAppendingPathComponent:@"weights"];
    [[NSFileManager defaultManager]
        createDirectoryAtPath:weight_directory
        withIntermediateDirectories:YES
        attributes:nil
        error:nil];
    [mil writeToFile:[directory stringByAppendingPathComponent:@"model.mil"]
          atomically:YES];
    for (NSString *name in weight_files) {
      [weight_files[name]
          writeToFile:[weight_directory stringByAppendingPathComponent:name]
               atomically:YES];
    }
    NSError *error = nil;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, @selector(compileWithQoS:options:error:), 21,
        execution_options, &error);
    if (!ok) {
      [[NSFileManager defaultManager] removeItemAtPath:directory error:nil];
      throw std::runtime_error(error_text(
          [compile_what stringByAppendingString:@" compilation failed"],
          error));
    }
    staged = true;
  };

  if (!restored) {
    compile_fresh();
  }
  NSError *error = nil;
  BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
      model, @selector(loadWithQoS:options:error:), 21, execution_options,
      &error);
  if (!ok && restored) {
    // Corrupt or incompatible native entry: purge it before compiling exactly
    // once more, otherwise compiledModelExists would keep returning the same
    // unusable artifact.
    NSLog(@"Gabbro: ANE compile cache fallback identifier=%@",
          identifier);
    SEL purge_selector = @selector(purgeCompiledModel);
    if ([model respondsToSelector:purge_selector]) {
      ((void (*)(id, SEL))objc_msgSend)(model, purge_selector);
    }
    compile_fresh();
    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, @selector(loadWithQoS:options:error:), 21, execution_options,
        &error);
  }
  if (!ok) {
    [[NSFileManager defaultManager] removeItemAtPath:directory error:nil];
    throw std::runtime_error(error_text(
        [load_what stringByAppendingString:@" load failed"], error));
  }
  return {
      staged ? directory : nil,
      staged ? cache_lock_entry : nil,
  };
}

NSData *make_blob(const void *bytes, size_t byte_count) {
  const size_t total = 128 + byte_count;
  auto *blob = static_cast<uint8_t *>(calloc(total, 1));
  if (!blob) {
    throw std::bad_alloc();
  }
  blob[0] = 0x01;
  blob[4] = 0x02;
  auto *chunk = blob + 64;
  chunk[0] = 0xef;
  chunk[1] = 0xbe;
  chunk[2] = 0xad;
  chunk[3] = 0xde;
  chunk[4] = 0x01;
  *reinterpret_cast<uint32_t *>(chunk + 8) = static_cast<uint32_t>(byte_count);
  *reinterpret_cast<uint32_t *>(chunk + 16) = 128;
  std::memcpy(blob + 128, bytes, byte_count);
  return [NSData dataWithBytesNoCopy:blob length:total freeWhenDone:YES];
}

NSString *fp16_linear_mil(int input_dim, int output_dim, int sequence_length) {
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", "
           "\"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, "
           "{\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
           "    tensor<fp16, [%d, %d, 1, 1]> w = const()[name=string(\"w\"), "
           "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string("
           "\"@model_path/weights/weight_data.bin\"), offset=uint64(64)))];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), "
           "val=tensor<int32, [2]>([1,1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), "
           "val=tensor<int32, [4]>([0,0,0,0])];\n"
           "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), "
           "val=tensor<int32, [2]>([1,1])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, "
           "pad=pd, pad_type=pt, strides=st, weight=w, x=x)"
           "[name=string(\"conv\")];\n"
           "  } -> (y);\n}\n",
          input_dim, sequence_length, output_dim, input_dim, output_dim,
          input_dim, output_dim, sequence_length];
}

std::vector<_Float16> fp16_rows(const float *weight, int output_dim,
                                int input_dim) {
  std::vector<_Float16> result(static_cast<size_t>(output_dim) * input_dim);
  std::transform(weight, weight + result.size(), result.begin(),
                 [](float value) { return static_cast<_Float16>(value); });
  return result;
}

IOSurfaceRef make_surface(size_t byte_count) {
  const size_t allocation = std::max<size_t>(
      65536, (byte_count + 65535) & ~static_cast<size_t>(65535));
  return IOSurfaceCreate((__bridge CFDictionaryRef) @{
    (id)kIOSurfaceWidth : @(allocation),
    (id)kIOSurfaceHeight : @1,
    (id)kIOSurfaceBytesPerElement : @1,
    (id)kIOSurfaceBytesPerRow : @(allocation),
    (id)kIOSurfaceAllocSize : @(allocation),
    (id)kIOSurfacePixelFormat : @0,
  });
}

bool row_contiguous(const array &value) {
  return value.flags().row_contiguous && value.strides(-1) == 1;
}

NSString *ane_fw_signal_option_key() {
  static NSString *const key = []() -> NSString * {
    load_ane_framework();
    id __unsafe_unretained *sym =
        static_cast<id __unsafe_unretained *>(
            dlsym(RTLD_DEFAULT, "kANEFEnableFWToFWSignal"));
    if (sym && *sym && [*sym isKindOfClass:[NSString class]]) {
      return [*sym copy];
    }
    return nil;
  }();
  return key;
}

NSDictionary *ane_fw_execution_options(NSDictionary *base_options) {
  NSString *fw_key = ane_fw_signal_option_key();
  if (!fw_key) {
    return base_options ? [base_options copy] : [@{} copy];
  }
  NSMutableDictionary *opts =
      base_options ? [base_options mutableCopy] : [NSMutableDictionary dictionary];
  opts[fw_key] = @YES;
  return opts;
}

constexpr int kAneAsyncSlots = 4;

struct AneAsyncState {
  struct Slot {
    uint64_t done_val = 0;
    uint64_t merge_val = 0;
    std::shared_ptr<std::atomic<bool>> cb_done;
  };

  AneAsyncState() {
    @autoreleasepool {
      auto &mlx_device = metal::device(Device::gpu);
      id<MTLDevice> device = (__bridge id<MTLDevice>)(static_cast<void *>(
          mlx_device.mtl_device()));
      ready_event = [device newSharedEvent];
      done_event = [device newSharedEvent];
      merge_done_event = [device newSharedEvent];
      if (!ready_event || !done_event || !merge_done_event) {
        [ready_event release];
        [done_event release];
        [merge_done_event release];
        ready_event = done_event = merge_done_event = nil;
        throw std::runtime_error(
            "Metal could not allocate ANE async shared events.");
      }
    }
  }

  ~AneAsyncState() {
    @autoreleasepool {
      std::array<std::shared_ptr<std::atomic<bool>>, kAneAsyncSlots> pending;
      {
        std::lock_guard<std::mutex> lock(mutex);
        for (int i = 0; i < kAneAsyncSlots; ++i) {
          pending[i] = slots[i].cb_done;
        }
      }
      {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait_for(lock, std::chrono::seconds(10), [&] {
          for (const auto &flag : pending) {
            if (flag && !flag->load(std::memory_order_acquire)) {
              return false;
            }
          }
          return true;
        });
      }
      [ready_event release];
      [done_event release];
      [merge_done_event release];
    }
  }

  id<MTLSharedEvent> ready_event = nil;
  id<MTLSharedEvent> done_event = nil;
  id<MTLSharedEvent> merge_done_event = nil;
  std::array<Slot, kAneAsyncSlots> slots{};
  uint64_t next_ready = 1;
  uint64_t next_done = 1;
  uint64_t next_merge = 1;
  std::atomic<int> next_slot{0};
  std::mutex mutex;
  std::condition_variable cv;
  std::string error;
};

} // namespace

// Ceiling on every wait for an ANE signal on the live request path. A healthy
// readiness spin resolves in microseconds (the producer buffer is committed
// and waited on before the evaluation thread is spawned) and a healthy
// evaluation in milliseconds-to-seconds (first-eval JIT), but a wedged ANE
// driver never signals at all (#2974) — without a bound, one lost signal
// spins a core forever and hangs the server.
constexpr std::chrono::seconds kAneWaitTimeout{30};

class AneLinearModel::Impl {
public:
  Impl(const float *weight, int output_dim, int input_dim, int sequence_length)
      : input_dim_(input_dim), output_dim_(output_dim),
        sequence_length_(sequence_length) {
    @autoreleasepool {
      load_ane_framework();
      execution_options_ = [@{} copy];
      auto dense = fp16_rows(weight, output_dim_, input_dim_);
      weight_bytes_ = dense.size() * sizeof(dense.front());
      NSData *mil = [fp16_linear_mil(input_dim_, output_dim_, sequence_length_)
          dataUsingEncoding:NSUTF8StringEncoding];
      NSData *data_blob = make_blob(dense.data(), weight_bytes_);

      NSDictionary *weights = @{
        @"@model_path/weights/weight_data.bin" :
            @{@"offset" : @0, @"data" : data_blob},
      };

      Class descriptor_class =
          NSClassFromString(@"_ANEInMemoryModelDescriptor");
      Class model_class = NSClassFromString(@"_ANEInMemoryModel");
      Class request_class = NSClassFromString(@"_ANERequest");
      Class surface_class = NSClassFromString(@"_ANEIOSurfaceObject");
      if (!descriptor_class || !model_class || !request_class ||
          !surface_class) {
        throw std::runtime_error(
            "Required private ANE classes are unavailable.");
      }

      id descriptor = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(
          descriptor_class, @selector(modelWithMILText:weights:optionsPlist:),
          mil, weights, nil);
      id model = ((id (*)(Class, SEL, id))objc_msgSend)(
          model_class, @selector(inMemoryModelWithDescriptor:), descriptor);
      if (!model) {
        throw std::runtime_error(
            "Private ANE in-memory model creation failed.");
      }

      id identifier = ((id (*)(id, SEL))objc_msgSend)(
          model, @selector(hexStringIdentifier));
      AneLoadResult load_result = load_or_compile_ane_model(
          model, identifier, execution_options_, mil, @{
            @"weight_data.bin" : data_blob,
          },
          @"ANE", @"ANE model");
      directory_ = [load_result.staging_directory copy];
      cache_lock_entry_ = [load_result.cache_lock_entry copy];
      model_ = [model retain];
      fw_execution_options_ = ane_fw_execution_options(execution_options_);
      async_state_ = std::make_shared<AneAsyncState>();

      auto &mlx_device = metal::device(Device::gpu);
      id<MTLDevice> device = (__bridge id<MTLDevice>)(static_cast<void *>(
          mlx_device.mtl_device()));
      event_ = [device newSharedEvent];
      if (!event_) {
        throw std::runtime_error("Metal could not create the ANE event.");
      }

      const size_t input_bytes = static_cast<size_t>(input_dim_) *
                                 sequence_length_ * sizeof(_Float16);
      const size_t output_bytes = static_cast<size_t>(output_dim_) *
                                  sequence_length_ * sizeof(_Float16);
      for (int slot = 0; slot < kAneAsyncSlots; ++slot) {
        input_surface_[slot] = make_surface(input_bytes);
        output_surface_[slot] = make_surface(output_bytes);
        if (!input_surface_[slot] || !output_surface_[slot]) {
          throw std::runtime_error("ANE IOSurface allocation failed.");
        }
        input_object_[slot] =
            [((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                surface_class, @selector(objectWithIOSurface:),
                input_surface_[slot]) retain];
        output_object_[slot] =
            [((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                surface_class, @selector(objectWithIOSurface:),
                output_surface_[slot]) retain];
        input_buffer_[slot] = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)(
            device, @selector(newBufferWithIOSurface:), input_surface_[slot]);
        output_buffer_[slot] = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)(
            device, @selector(newBufferWithIOSurface:), output_surface_[slot]);
        if (!input_object_[slot] || !output_object_[slot] ||
            !input_buffer_[slot] || !output_buffer_[slot]) {
          throw std::runtime_error("Metal could not wrap the ANE IOSurfaces.");
        }
        request_[slot] =
            [((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                request_class,
                @selector(requestWithInputs:inputIndices:outputs:outputIndices:
                          weightsBuffer:perfStats:procedureIndex:),
                @[ input_object_[slot] ], @[ @0 ], @[ output_object_[slot] ],
                @[ @0 ], nil, nil, @0) retain];
        if (!request_[slot]) {
          throw std::runtime_error("ANE request creation failed.");
        }
      }
    }
  }

  ~Impl() {
    @autoreleasepool {
      {
        std::unique_lock<std::mutex> lock(state_mutex_);
        completion_cv_.wait_for(lock, std::chrono::seconds(10),
                                [this] { return completed_ >= submitted_; });
      }
      async_state_.reset();
      if (model_) {
        NSError *error = nil;
        ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            model_, @selector(unloadWithQoS:error:), 21, &error);
      }
      remove_ane_staging_directory(directory_, cache_lock_entry_);
      for (int slot = 0; slot < kAneAsyncSlots; ++slot) {
        [request_[slot] release];
        [input_buffer_[slot] release];
        [output_buffer_[slot] release];
        [input_object_[slot] release];
        [output_object_[slot] release];
        if (input_surface_[slot])
          CFRelease(input_surface_[slot]);
        if (output_surface_[slot])
          CFRelease(output_surface_[slot]);
      }
      [execution_options_ release];
      [fw_execution_options_ release];
      [event_ release];
      [model_ release];
      [directory_ release];
      [cache_lock_entry_ release];
    }
  }

  int next_async_slot() {
    return async_state_->next_slot.fetch_add(1, std::memory_order_relaxed) &
           (kAneAsyncSlots - 1);
  }

  void wait_slot_ready_for_reuse(int slot) {
    slot &= (kAneAsyncSlots - 1);
    std::shared_ptr<std::atomic<bool>> cb_done;
    {
      std::lock_guard<std::mutex> lock(async_state_->mutex);
      if (!async_state_->error.empty()) {
        throw std::runtime_error("Prior async ANE evaluation failed: " +
                                 async_state_->error);
      }
      cb_done = async_state_->slots[slot].cb_done;
    }
    if (cb_done && !cb_done->load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(async_state_->mutex);
      const bool settled = async_state_->cv.wait_for(
          lock, kAneWaitTimeout,
          [&] { return cb_done->load(std::memory_order_acquire); });
      if (!settled) {
        if (async_state_->error.empty()) {
          async_state_->error =
              "Async ANE evaluation timed out waiting for slot reuse";
        }
        throw std::runtime_error(async_state_->error);
      }
      if (!async_state_->error.empty()) {
        throw std::runtime_error("Prior async ANE evaluation failed: " +
                                 async_state_->error);
      }
    }
    // No host wait on merge_done_event is needed here: the caller encodes the
    // new pack_cb on the same FIFO Metal command queue strictly after the prior
    // merge_cb, and the new ANE evaluation waits for pack_cb's ready_event
    // before touching input_surface_[slot] or output_surface_[slot].
    // ~AneAsyncState still drains merge_done_event before releasing surfaces.
  }

  void *alloc_ready_signal(uint64_t &out_ready_value) {
    std::lock_guard<std::mutex> lock(async_state_->mutex);
    out_ready_value = async_state_->next_ready++;
    return (__bridge void *)async_state_->ready_event;
  }

  void encode_signal_ready(MTL::CommandBuffer *command_buffer,
                           void *ready_event, uint64_t ready_value) {
    id<MTLCommandBuffer> buffer =
        (__bridge id<MTLCommandBuffer>)(static_cast<void *>(command_buffer));
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)ready_event;
    [buffer encodeSignalEvent:ev value:ready_value];
  }

  void attach_pack_error_guard(MTL::CommandBuffer *command_buffer,
                               void *ready_event, uint64_t ready_value) {
    id<MTLCommandBuffer> buffer =
        (__bridge id<MTLCommandBuffer>)(static_cast<void *>(command_buffer));
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)ready_event;
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
      if (completed.status == MTLCommandBufferStatusError) {
        [ev setSignaledValue:ready_value];
      }
    }];
  }

  void submit_fw_async(int slot, void *shared_ready_event, uint64_t ready_value,
                       bool reuse) {
    slot &= (kAneAsyncSlots - 1);
    @autoreleasepool {
      id<MTLSharedEvent> ready_ev =
          (__bridge id<MTLSharedEvent>)shared_ready_event;
      id ready_ios = ((id (*)(id, SEL))objc_msgSend)(
          ready_ev, @selector(IOSurfaceSharedEvent));
      id done_ios = ((id (*)(id, SEL))objc_msgSend)(
          async_state_->done_event, @selector(IOSurfaceSharedEvent));
      uint64_t done_val = 0;
      uint64_t merge_val = 0;
      {
        std::lock_guard<std::mutex> lock(async_state_->mutex);
        if (!async_state_->error.empty()) {
          throw std::runtime_error("Prior async ANE evaluation failed: " +
                                   async_state_->error);
        }
        done_val = async_state_->next_done++;
        merge_val = async_state_->next_merge++;
      }

      id wait_ev = ((id (*)(Class, SEL, uint64_t, id, NSUInteger))objc_msgSend)(
          NSClassFromString(@"_ANESharedWaitEvent"),
          @selector(waitEventWithValue:sharedEvent:eventType:), ready_value,
          ready_ios, 0);
      id sig_ev =
          ((id (*)(Class, SEL, uint64_t, uint32_t, NSUInteger, id))objc_msgSend)(
              NSClassFromString(@"_ANESharedSignalEvent"),
              @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
              done_val, static_cast<uint32_t>(output_index_), 0, done_ios);
      id shared_events = ((id (*)(Class, SEL, id, id))objc_msgSend)(
          NSClassFromString(@"_ANESharedEvents"),
          @selector(sharedEventsWithSignalEvents:waitEvents:), @[ sig_ev ],
          @[ wait_ev ]);
      id req = reuse ? request_[slot] :
          ((id (*)(Class, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
              NSClassFromString(@"_ANERequest"),
              @selector(requestWithInputs:inputIndices:outputs:outputIndices:
                        weightsBuffer:perfStats:procedureIndex:sharedEvents:),
              @[ input_object_[slot] ], @[ @(input_index_) ],
              @[ output_object_[slot] ], @[ @(output_index_) ], nil, nil,
              @(procedure_index_), shared_events);
      if (reuse) {
        ((void (*)(id, SEL, id))objc_msgSend)(req, @selector(setSharedEvents:), shared_events);
      }
      if (!req) {
        throw std::runtime_error("Failed to build async FW ANE request.");
      }

      auto cb_done = std::make_shared<std::atomic<bool>>(false);
      auto state = async_state_;
      void (^handler)(BOOL, NSError *) = ^(BOOL ok, NSError *err) {
        if (!ok || err) {
          std::lock_guard<std::mutex> lock(state->mutex);
          if (state->error.empty()) {
            state->error = error_text(@"Async ANE evaluation failed", err);
          }
        }
        cb_done->store(true, std::memory_order_release);
        state->cv.notify_all();
      };
      ((void (*)(id, SEL, id))objc_msgSend)(
          req, @selector(setCompletionHandler:), handler);

      {
        std::lock_guard<std::mutex> lock(async_state_->mutex);
        async_state_->slots[slot] = {done_val, merge_val, cb_done};
      }

      NSError *error = nil;
      BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id,
                           NSError **))objc_msgSend)(
          model_, @selector(evaluateWithQoS:options:request:error:), 21,
          fw_execution_options_, req, &error);
      if (!ok) {
        std::string msg = error_text(@"Async ANE submission failed", error);
        {
          std::lock_guard<std::mutex> lock(async_state_->mutex);
          if (async_state_->error.empty()) {
            async_state_->error = msg;
          }
          async_state_->slots[slot] = {0, 0, nullptr};
        }
        cb_done->store(true, std::memory_order_release);
        async_state_->cv.notify_all();
        throw std::runtime_error(msg);
      }
    }
  }

  void encode_wait_done(MTL::CommandBuffer *command_buffer, int slot) {
    slot &= (kAneAsyncSlots - 1);
    uint64_t done_val = 0;
    {
      std::lock_guard<std::mutex> lock(async_state_->mutex);
      done_val = async_state_->slots[slot].done_val;
    }
    if (done_val > 0) {
      id<MTLCommandBuffer> buffer =
          (__bridge id<MTLCommandBuffer>)(static_cast<void *>(command_buffer));
      [buffer encodeWaitForEvent:async_state_->done_event value:done_val];
    }
  }

  void encode_signal_merge(MTL::CommandBuffer *command_buffer, int slot) {
    slot &= (kAneAsyncSlots - 1);
    uint64_t merge_val = 0;
    {
      std::lock_guard<std::mutex> lock(async_state_->mutex);
      merge_val = async_state_->slots[slot].merge_val;
    }
    if (merge_val > 0) {
      id<MTLCommandBuffer> buffer =
          (__bridge id<MTLCommandBuffer>)(static_cast<void *>(command_buffer));
      [buffer encodeSignalEvent:async_state_->merge_done_event value:merge_val];
    }
  }

  bool has_error() {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!completion_error_.empty()) {
        return true;
      }
    }
    if (async_state_) {
      std::lock_guard<std::mutex> lock(async_state_->mutex);
      if (!async_state_->error.empty()) {
        return true;
      }
    }
    return false;
  }

  AneLinearModel::Ticket begin(MTL::CommandBuffer *command_buffer) {
    std::unique_lock<std::mutex> lock(state_mutex_);
    if (!completion_error_.empty()) {
      throw std::runtime_error("Prior ANE evaluation failed: " +
                               completion_error_);
    }
    if (submitted_ != completed_) {
      // A pending evaluation can be legitimately in flight for a moment
      // (another request aborted between spawn and wait); give it one bounded
      // grace period, then latch — a counter stuck past the timeout is the
      // wedged-driver state and must not stay indistinguishable from a race.
      const bool settled = completion_cv_.wait_for(
          lock, kAneWaitTimeout, [this] { return completed_ >= submitted_; });
      if (!settled) {
        if (completion_error_.empty()) {
          completion_error_ = "a prior ANE evaluation never completed";
        }
        throw std::runtime_error("Prior ANE evaluation failed: " +
                                 completion_error_);
      }
      if (!completion_error_.empty()) {
        throw std::runtime_error("Prior ANE evaluation failed: " +
                                 completion_error_);
      }
    }
    const uint64_t ready = next_event_value_++;
    const uint64_t done = next_event_value_++;
    ++submitted_;
    id<MTLCommandBuffer> buffer =
        (__bridge id<MTLCommandBuffer>)(static_cast<void *>(command_buffer));
    if (command_buffer) {
      [buffer encodeSignalEvent:event_ value:ready];
    } else {
      [event_ setSignaledValue:ready];
    }
    return {ready, done};
  }

  void evaluate_and_signal(AneLinearModel::Ticket ticket) {
    const auto deadline = std::chrono::steady_clock::now() + kAneWaitTimeout;
    while ([event_ signaledValue] < ticket.ready) {
      if (std::chrono::steady_clock::now() >= deadline) {
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          completion_error_ =
              "ANE readiness signal timed out; the producer command buffer "
              "never signaled the shared event";
          ++completed_;
        }
        [event_ setSignaledValue:ticket.done];
        completion_cv_.notify_all();
        return;
      }
      std::this_thread::yield();
    }
    NSError *error = nil;
    BOOL ok = false;
      ok = ((BOOL (*)(id, SEL, unsigned int, id, id,
                      NSError **))objc_msgSend)(
          model_, @selector(evaluateWithQoS:options:request:error:), 21,
          execution_options_, request_[0], &error);
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!ok) {
        completion_error_ = error_text(@"ANE evaluation failed", error);
      }
      ++completed_;
    }
    // A CPU-side MTLSharedEvent signal wakes the independent merge command
    // buffer without imposing ANE's private request-wide shared-event fence,
    // which serializes concurrent GPU work on current macOS drivers.
    [event_ setSignaledValue:ticket.done];
    completion_cv_.notify_all();
  }

  void end(MTL::CommandBuffer *command_buffer, AneLinearModel::Ticket ticket) {
    id<MTLCommandBuffer> buffer =
        (__bridge id<MTLCommandBuffer>)(static_cast<void *>(command_buffer));
    [buffer encodeWaitForEvent:event_ value:ticket.done];
  }

  void cancel_ticket(AneLinearModel::Ticket ticket) {
    // The ticket's producer command buffer failed, so its encoded ready
    // signal will never fire. Retire the ticket before any evaluation thread
    // is spawned: balance the counters, publish the done value, and wake any
    // waiter. This is a per-submission failure (typically a request abort
    // tearing down Metal state mid-prefill), not a program fault, so
    // completion_error_ is left clear and the next request may use this
    // program again.
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      ++completed_;
    }
    [event_ setSignaledValue:ticket.done];
    completion_cv_.notify_all();
  }

  void wait(AneLinearModel::Ticket) {
    std::unique_lock<std::mutex> lock(state_mutex_);
    const bool finished = completion_cv_.wait_for(
        lock, kAneWaitTimeout, [this] { return completed_ >= submitted_; });
    if (!finished) {
      // The evaluation thread is parked inside the private ANE framework and
      // cannot be unblocked from here; latch the error so begin() refuses
      // further dispatches to this program and the per-module fallback takes
      // over, instead of the caller sleeping forever.
      if (completion_error_.empty()) {
        completion_error_ = "ANE evaluation timed out; the driver never "
                            "signaled completion for this program";
      }
      throw std::runtime_error(completion_error_);
    }
    if (!completion_error_.empty()) {
      throw std::runtime_error(completion_error_);
    }
  }

  void warmup() {
    AneLinearModel::Ticket ticket{};
    {
      std::unique_lock<std::mutex> lock(state_mutex_);
      const bool idle = completion_cv_.wait_for(
          lock, kAneWaitTimeout, [this] { return submitted_ == completed_; });
      if (!idle) {
        throw std::runtime_error(
            "Prior ANE evaluation never completed; refusing to warm this "
            "program");
      }
      if (!completion_error_.empty()) {
        throw std::runtime_error("Prior ANE evaluation failed: " +
                                 completion_error_);
      }
      ticket.ready = next_event_value_++;
      ticket.done = next_event_value_++;
      ++submitted_;
    }
    // Host-side ready signal: there is no producer command buffer, the
    // input surface holds whatever it holds. evaluate_and_signal's readiness
    // spin-wait passes immediately and the evaluation result is discarded.
    [event_ setSignaledValue:ticket.ready];
    evaluate_and_signal(ticket);
    wait(ticket);
  }

  int input_dim_;
  int output_dim_;
  int sequence_length_;
  int procedure_index_ = 0;
  NSUInteger input_index_ = 0;
  NSUInteger output_index_ = 0;
  // Program weight payload for this procedure, wired by the ANE driver.
  size_t weight_bytes_ = 0;
  id model_ = nil;
  NSString *directory_ = nil;
  NSString *cache_lock_entry_ = nil;
  std::array<IOSurfaceRef, kAneAsyncSlots> input_surface_{};
  std::array<IOSurfaceRef, kAneAsyncSlots> output_surface_{};
  std::array<id, kAneAsyncSlots> input_object_{};
  std::array<id, kAneAsyncSlots> output_object_{};
  std::array<id<MTLBuffer>, kAneAsyncSlots> input_buffer_{};
  std::array<id<MTLBuffer>, kAneAsyncSlots> output_buffer_{};
  std::array<id, kAneAsyncSlots> request_{};
  id<MTLSharedEvent> event_ = nil;
  NSDictionary *execution_options_ = nil;
  NSDictionary *fw_execution_options_ = nil;
  uint64_t next_event_value_ = 1;
  uint64_t submitted_ = 0;
  uint64_t completed_ = 0;
  std::string completion_error_;
  std::mutex state_mutex_;
  std::condition_variable completion_cv_;
  std::shared_ptr<AneAsyncState> async_state_;
};

AneLinearModel::AneLinearModel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AneLinearModel::~AneLinearModel() = default;
bool AneLinearModel::has_error() { return impl_->has_error(); }
int AneLinearModel::input_dim() const { return impl_->input_dim_; }
int AneLinearModel::output_dim() const { return impl_->output_dim_; }
int AneLinearModel::sequence_length() const { return impl_->sequence_length_; }
size_t AneLinearModel::weight_bytes() const { return impl_->weight_bytes_; }
MTL::Buffer *AneLinearModel::input_buffer(int slot) const {
  return reinterpret_cast<MTL::Buffer *>(
      impl_->input_buffer_[slot & (kAneAsyncSlots - 1)]);
}
MTL::Buffer *AneLinearModel::output_buffer(int slot) const {
  return reinterpret_cast<MTL::Buffer *>(
      impl_->output_buffer_[slot & (kAneAsyncSlots - 1)]);
}
int AneLinearModel::next_async_slot() { return impl_->next_async_slot(); }
void AneLinearModel::wait_slot_ready_for_reuse(int slot) {
  impl_->wait_slot_ready_for_reuse(slot);
}
void AneLinearModel::encode_wait_done(MTL::CommandBuffer *command_buffer,
                                      int slot) {
  impl_->encode_wait_done(command_buffer, slot);
}
void AneLinearModel::encode_signal_merge(MTL::CommandBuffer *command_buffer,
                                         int slot) {
  impl_->encode_signal_merge(command_buffer, slot);
}
void AneLinearModel::submit_fw_async(int slot, void *shared_ready_event,
                                     uint64_t ready_value,
                                     bool reuse) {
  impl_->submit_fw_async(slot, shared_ready_event, ready_value,
                         reuse);
}
void *AneLinearModel::alloc_ready_signal(uint64_t &out_ready_value) {
  return impl_->alloc_ready_signal(out_ready_value);
}
void AneLinearModel::encode_signal_ready(MTL::CommandBuffer *command_buffer,
                                         void *ready_event,
                                         uint64_t ready_value) {
  impl_->encode_signal_ready(command_buffer, ready_event, ready_value);
}
void AneLinearModel::attach_pack_error_guard(MTL::CommandBuffer *command_buffer,
                                             void *ready_event,
                                             uint64_t ready_value) {
  impl_->attach_pack_error_guard(command_buffer, ready_event, ready_value);
}
AneLinearModel::Ticket
AneLinearModel::begin(MTL::CommandBuffer *command_buffer) {
  return impl_->begin(command_buffer);
}
void AneLinearModel::execute(AneLinearModel::Ticket ticket) {
  @autoreleasepool {
    impl_->evaluate_and_signal(ticket);
  }
}
void AneLinearModel::wait(AneLinearModel::Ticket ticket) {
  impl_->wait(ticket);
}
void AneLinearModel::cancel_ticket(AneLinearModel::Ticket ticket) {
  impl_->cancel_ticket(ticket);
}

#if defined(__ARM_NEON)
// IOSurface is channel-major. Transpose the FP16 bit patterns without rounding.
static void transpose8(const uint16_t *src, int stride, uint16_t *dst, int pitch) {
  uint16x8x2_t pairs[4];
  for (int i = 0; i < 4; ++i) {
    pairs[i] = vtrnq_u16(vld1q_u16(src + 2 * i * stride),
                         vld1q_u16(src + (2 * i + 1) * stride));
  }
  for (int i = 0; i < 2; ++i) {
    auto lo = vtrnq_u32(vreinterpretq_u32_u16(pairs[0].val[i]),
                        vreinterpretq_u32_u16(pairs[1].val[i]));
    auto hi = vtrnq_u32(vreinterpretq_u32_u16(pairs[2].val[i]),
                        vreinterpretq_u32_u16(pairs[3].val[i]));
    for (int j = 0; j < 2; ++j) {
      auto a = vreinterpretq_u64_u32(lo.val[j]);
      auto b = vreinterpretq_u64_u32(hi.val[j]);
      vst1q_u16(dst + (i + 2 * j) * pitch,
                vreinterpretq_u16_u64(vzip1q_u64(a, b)));
      vst1q_u16(dst + (i + 2 * j + 4) * pitch,
                vreinterpretq_u16_u64(vzip2q_u64(a, b)));
    }
  }
}
#endif

void AneLinearModel::project_rows(const void *src, void *dst, int rows) {
  const int width = sequence_length();
  if (!src || !dst || rows <= 0 || rows > width) {
    throw std::invalid_argument("Expected non-shared ANE projection rows.");
  }
  // An IOSurface-backed private Metal buffer need not expose contents().
  auto transfer = [&](IOSurfaceRef surface, int channels, bool input) {
    IOSurfaceLockOptions flags = input ? IOSurfaceLockOptions(0) : kIOSurfaceLockReadOnly;
    if (IOSurfaceLock(surface, flags, nullptr) != kIOReturnSuccess) {
      throw std::runtime_error("Cannot lock ANE surface.");
    }
    auto *data = static_cast<uint16_t *>(IOSurfaceGetBaseAddress(surface));
    if (data) {
      int j = 0;
#if defined(__ARM_NEON)
      if (channels % 8 == 0) {
        for (; j + 8 <= rows; j += 8) {
          for (int k = 0; k < channels; k += 8) {
            auto *plane = data + k * width + j;
            int offset = j * channels + k;
            if (input) {
              transpose8(static_cast<const uint16_t *>(src) + offset, channels,
                         plane, width);
            } else {
              transpose8(plane, width, static_cast<uint16_t *>(dst) + offset,
                         channels);
            }
          }
        }
      }
#endif
      for (; j < rows; ++j) {
        for (int k = 0; k < channels; ++k) {
          if (input) {
            data[k * width + j] =
                static_cast<const uint16_t *>(src)[j * channels + k];
          } else {
            static_cast<uint16_t *>(dst)[j * channels + k] =
                data[k * width + j];
          }
        }
      }
    }
    if (IOSurfaceUnlock(surface, flags, nullptr) != kIOReturnSuccess || !data) {
      throw std::runtime_error("Cannot transfer ANE surface.");
    }
  };
  transfer(impl_->input_surface_[0], input_dim(), true);
  auto ticket = begin(nullptr);
  execute(ticket);
  wait(ticket);
  transfer(impl_->output_surface_[0], output_dim(), false);
}

void AneLinearModel::warmup() {
  @autoreleasepool {
    impl_->warmup();
  }
}
void AneLinearModel::end(MTL::CommandBuffer *command_buffer,
                         AneLinearModel::Ticket ticket) {
  impl_->end(command_buffer, ticket);
}

bool ane_available() {
  @autoreleasepool {
    try {
      load_ane_framework();
      Class descriptor = NSClassFromString(@"_ANEInMemoryModelDescriptor");
      Class model = NSClassFromString(@"_ANEInMemoryModel");
      Class request = NSClassFromString(@"_ANERequest");
      auto &d = metal::device(Device::gpu);
      id<MTLDevice> device =
          (__bridge id<MTLDevice>)(static_cast<void *>(d.mtl_device()));
      return descriptor && model && request &&
             [device respondsToSelector:@selector(newBufferWithIOSurface:)];
    } catch (...) {
      return false;
    }
  }
}

bool ane_fw_events_available() {
  static const bool available = [] {
    @autoreleasepool {
      try {
        if (!ane_available()) {
          return false;
        }
        if (!ane_fw_signal_option_key()) {
          return false;
        }
        if (!NSClassFromString(@"_ANESharedWaitEvent") ||
            !NSClassFromString(@"_ANESharedSignalEvent") ||
            !NSClassFromString(@"_ANESharedEvents")) {
          return false;
        }
        auto &d = metal::device(Device::gpu);
        id<MTLDevice> device =
            (__bridge id<MTLDevice>)(static_cast<void *>(d.mtl_device()));
        id<MTLSharedEvent> ev = [device newSharedEvent];
        const bool ok =
            ev != nil &&
            [ev respondsToSelector:@selector(IOSurfaceSharedEvent)];
        [ev release];
        return ok;
      } catch (...) {
        return false;
      }
    }
  }();
  return available;
}

std::shared_ptr<AneLinearModel>
ane_compile_fp16_linear(const array &weight, int sequence_length) {
  if (!ane_available()) {
    throw std::runtime_error("Private ANE runtime is unavailable.");
  }
  if (weight.dtype() != float32 || weight.ndim() != 2 ||
      !row_contiguous(weight) || sequence_length <= 1) {
    throw std::invalid_argument(
        "ANE fp16 weight must be a contiguous rank-2 float32 MLX array.");
  }
  auto impl = std::make_unique<AneLinearModel::Impl>(
      weight.data<float>(), static_cast<int>(weight.shape(0)),
      static_cast<int>(weight.shape(1)), sequence_length);
  return std::shared_ptr<AneLinearModel>(new AneLinearModel(std::move(impl)));
}

class MtpTiles : public Primitive {
 public:
  MtpTiles(Stream stream, std::shared_ptr<AneLinearModel> model)
      : Primitive(stream), model_(std::move(model)) {}

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("MTP tiles require Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, std::vector<array> &outputs) override {
    auto &device = metal::device(stream().device);
    auto &enc = metal::get_command_encoder(stream());
    auto library = device.get_library("gabbro_quant_matmul_kernels", binary_dir());
    auto transpose = device.get_kernel("qwen35_ane_pack_input_tiled_float16_t", library);
    auto dispatch = [&](int rows, int cols) {
      enc.set_bytes(rows, 2);
      enc.set_bytes(cols, 3);
      enc.dispatch_threadgroups(MTL::Size((cols + 31) / 32, (rows + 31) / 32, 1),
                                MTL::Size(32, 8, 1));
      enc.end_encoding();
    };
    std::array<int, kAneAsyncSlots> slots;
    for (size_t i = 0; i < inputs.size(); ++i) {
      int slot = slots[i] = model_->next_async_slot();
      model_->wait_slot_ready_for_reuse(slot);
      enc.set_compute_pipeline_state(transpose);
      enc.set_input_array(inputs[i], 0);
      enc.set_buffer(model_->input_buffer(slot), 1);
      dispatch(model_->sequence_length(), model_->input_dim());
      auto *cb = enc.get_command_buffer();
      uint64_t value;
      void *event = model_->alloc_ready_signal(value);
      model_->encode_signal_ready(cb, event, value);
      model_->attach_pack_error_guard(cb, event, value);
      model_->submit_fw_async(slot, event, value);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto &out = outputs[i];
      out.set_data(allocator::malloc(out.nbytes()));
      auto *cb = enc.get_command_buffer();
      model_->encode_wait_done(cb, slots[i]);
      enc.set_compute_pipeline_state(transpose);
      enc.set_buffer(model_->output_buffer(slots[i]), 0);
      enc.set_output_array(out, 1);
      dispatch(model_->output_dim(), model_->sequence_length());
      model_->encode_signal_merge(cb, slots[i]);
    }
    enc.get_command_buffer()->addCompletedHandler(
        MTL::HandlerFunction([model = model_](MTL::CommandBuffer *) {}));
  }

  DEFINE_NAME(MtpTiles)
  bool is_equivalent(const Primitive &other) const override {
    return model_ == static_cast<const MtpTiles &>(other).model_;
  }

 private:
  std::shared_ptr<AneLinearModel> model_;
};

array AneLinearModel::project_tiles(const array &x) {
  const int width = sequence_length();
  if (x.ndim() != 2 || x.dtype() != float16 || x.shape(1) != input_dim() ||
      x.shape(0) == 0 || x.shape(0) % width) {
    throw std::invalid_argument("Expected complete FP16 MTP tiles");
  }
  std::vector<array> result;
  for (int first = 0; first < x.shape(0);) {
    std::vector<array> inputs;
    while (first < x.shape(0) && inputs.size() < kAneAsyncSlots) {
      inputs.push_back(contiguous(slice(x, {first, 0}, {first + width, input_dim()})));
      first += width;
    }
    auto outputs = array::make_arrays(
        std::vector<Shape>(inputs.size(), {width, output_dim()}),
        std::vector<Dtype>(inputs.size(), float16),
        std::make_shared<MtpTiles>(default_stream(Device::gpu), shared_from_this()), inputs);
    // Submit before another group can wait on reuse of these same slots.
    eval(outputs);
    result.insert(result.end(), outputs.begin(), outputs.end());
  }
  return concatenate(result, 0);
}

class SharedExpertTile : public Primitive {
 public:
  SharedExpertTile(Stream stream, std::shared_ptr<AneLinearModel> model, int slot,
                   bool launch)
      : Primitive(stream), model_(std::move(model)), slot_(slot), launch_(launch) {}

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Shared expert requires Metal");
  }

  void eval_gpu(const std::vector<array> &xs, std::vector<array> &ys) override {
    auto &device = metal::device(stream().device);
    auto &enc = metal::get_command_encoder(stream());
    auto lib = device.get_library("gabbro_quant_matmul_kernels", binary_dir());
    auto kernel = device.get_kernel(launch_ ? "mtp_pack_scaled" : "mtp_unpack_scaled", lib);
    auto &y = ys[0];
    y.set_data(allocator::malloc(y.nbytes()));
    uint32_t rows = xs[0].shape(0);
    uint32_t channels = launch_ ? model_->input_dim() : model_->output_dim();
    uint32_t width = model_->sequence_length();
    const uint32_t shape[4] = {rows, channels, width, 0};
    enc.end_encoding();
    auto *cb = enc.get_command_buffer();
    if (launch_) model_->wait_slot_ready_for_reuse(slot_);
    else model_->encode_wait_done(cb, slot_);
    enc.set_compute_pipeline_state(kernel);
    if (launch_) {
      enc.set_input_array(xs[0], 0);
      enc.set_buffer(model_->input_buffer(slot_), 1);
    } else {
      enc.set_buffer(model_->output_buffer(slot_), 0);
      enc.set_output_array(y, 1);
    }
    enc.set_input_array(xs[1], 2);
    enc.set_bytes(shape, 4, 3);
    enc.dispatch_threads(launch_ ? MTL::Size(channels, width, 1)
                                 : MTL::Size(width, channels, 1),
                         MTL::Size(16, 16, 1));
    enc.end_encoding();
    if (launch_) {
      uint64_t value;
      void *event = model_->alloc_ready_signal(value);
      model_->encode_signal_ready(cb, event, value);
      model_->attach_pack_error_guard(cb, event, value);
      model_->submit_fw_async(slot_, event, value, true);
    } else {
      model_->encode_signal_merge(cb, slot_);
    }
    cb->addCompletedHandler(MTL::HandlerFunction([model = model_](MTL::CommandBuffer *) {}));
  }

  DEFINE_NAME(SharedExpertTile)
  bool is_equivalent(const Primitive &) const override { return false; }

 private:
  std::shared_ptr<AneLinearModel> model_;
  int slot_;
  bool launch_;
};

array AneLinearModel::project_shared(const array &x, const array &scale,
                                     const array &routed) {
  const int width = sequence_length();
  if (x.ndim() != 2 || x.dtype() != float16 || x.shape(1) != input_dim() ||
      x.shape(0) == 0 || scale.dtype() != float32 || scale.shape() != Shape{x.shape(0), 1} ||
      input_dim() % 16 || output_dim() % 16 || width % 16) {
    throw std::invalid_argument("Invalid scaled projection");
  }
  std::vector<array> outputs;
  auto stream = default_stream(Device::gpu);
  for (int i = 0; i < x.shape(0); i += width) {
    const int end = std::min(i + width, x.shape(0));
    const int slot = next_async_slot();
    auto factors = contiguous(slice(scale, {i, 0}, {end, 1}));
    auto input = contiguous(slice(x, {i, 0}, {end, input_dim()}));
    auto launch = array({end - i, 1}, mlx::core::uint8,
        std::make_shared<SharedExpertTile>(stream, shared_from_this(), slot, true),
        {input, factors});
    async_eval({launch});
    if (i == 0) async_eval({routed});
    outputs.emplace_back(Shape{end - i, output_dim()}, float16,
        std::make_shared<SharedExpertTile>(stream, shared_from_this(), slot, false),
        std::vector<array>{launch, factors});
    // Schedule reads before the next write to the same IOSurface.
    if (outputs.size() % kAneAsyncSlots == 0) eval(outputs);
  }
  return concatenate(outputs, 0);
}

} // namespace omlx::quant_matmul
