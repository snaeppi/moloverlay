#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace {

const char kKernelSource[] = {
#embed "kernels.metal"
    , 0};

struct Gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
};

Gpu make_gpu() {
  Gpu gpu;
  gpu.device = MTLCreateSystemDefaultDevice();
  if (!gpu.device) throw std::runtime_error("no Metal device");
  gpu.queue = [gpu.device newCommandQueue];
  NSError *error = nil;
  gpu.library = [gpu.device newLibraryWithSource:@(kKernelSource) options:nil error:&error];
  if (!gpu.library)
    throw std::runtime_error(std::string("Metal compile failed: ") +
                             error.localizedDescription.UTF8String);
  return gpu;
}

Gpu &gpu() {
  static Gpu instance = make_gpu();
  return instance;
}

}  // namespace

NB_MODULE(_core, m) {
  m.def("device_name", [] { return std::string(gpu().device.name.UTF8String); });
}
