#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace {

const char kKernelSource[] = {
#embed "kernels.metal"
    , 0};

constexpr NSUInteger kSimdWidth = 32;

struct Gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> self_overlap;
};

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                     NSString *name) {
  NSError *error = nil;
  id<MTLFunction> function = [library newFunctionWithName:name];
  id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function
                                                                            error:&error];
  if (!state)
    throw std::runtime_error(std::string("pipeline failed: ") +
                             error.localizedDescription.UTF8String);
  return state;
}

Gpu make_gpu() {
  Gpu gpu;
  gpu.device = MTLCreateSystemDefaultDevice();
  if (!gpu.device) throw std::runtime_error("no Metal device");
  gpu.queue = [gpu.device newCommandQueue];
  NSError *error = nil;
  id<MTLLibrary> library = [gpu.device newLibraryWithSource:@(kKernelSource)
                                                    options:nil
                                                      error:&error];
  if (!library)
    throw std::runtime_error(std::string("Metal compile failed: ") +
                             error.localizedDescription.UTF8String);
  gpu.self_overlap = pipeline(gpu.device, library, @"self_overlap");
  return gpu;
}

Gpu &gpu() {
  static Gpu instance = make_gpu();
  return instance;
}

using Atoms = nb::ndarray<const float, nb::numpy, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
using Offsets = nb::ndarray<const uint32_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using FloatArray = nb::ndarray<nb::numpy, float>;

id<MTLBuffer> upload(const void *data, size_t bytes) {
  return [gpu().device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

FloatArray to_numpy(id<MTLBuffer> buffer, std::initializer_list<size_t> shape) {
  size_t size = 1;
  for (size_t s : shape) size *= s;
  float *data = new float[size];
  std::memcpy(data, buffer.contents, size * sizeof(float));
  nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<float *>(p); });
  return FloatArray(data, shape, owner);
}

void dispatch_simdgroups(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                         NSUInteger groups) {
  [encoder setComputePipelineState:state];
  [encoder dispatchThreads:MTLSizeMake(groups * kSimdWidth, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(state.maxTotalThreadsPerThreadgroup, 1, 1)];
}

void run(void (^encode)(id<MTLComputeCommandEncoder>)) {
  id<MTLCommandBuffer> command = [gpu().queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  encode(encoder);
  [encoder endEncoding];
  [command commit];
  [command waitUntilCompleted];
  if (command.error)
    throw std::runtime_error(std::string("GPU command failed: ") +
                             command.error.localizedDescription.UTF8String);
}

class Shapes {
 public:
  Shapes(Atoms atoms, Offsets offsets)
      : count_(offsets.shape(0) - 1),
        atoms_(upload(atoms.data(), atoms.nbytes())),
        offsets_(upload(offsets.data(), offsets.nbytes())) {}

  FloatArray self_overlap() const {
    id<MTLBuffer> out = [gpu().device newBufferWithLength:count_ * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
    run(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setBuffer:atoms_ offset:0 atIndex:0];
      [encoder setBuffer:offsets_ offset:0 atIndex:1];
      [encoder setBuffer:out offset:0 atIndex:2];
      dispatch_simdgroups(encoder, gpu().self_overlap, count_);
    });
    return to_numpy(out, {count_});
  }

 private:
  size_t count_;
  id<MTLBuffer> atoms_;
  id<MTLBuffer> offsets_;
};

}  // namespace

NB_MODULE(_core, m) {
  m.def("device_name", [] { return std::string(gpu().device.name.UTF8String); });
  nb::class_<Shapes>(m, "Shapes")
      .def(nb::init<Atoms, Offsets>())
      .def("self_overlap", &Shapes::self_overlap);
}
