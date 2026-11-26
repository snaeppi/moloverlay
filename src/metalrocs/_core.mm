#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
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
  id<MTLComputePipelineState> self_color;
  id<MTLComputePipelineState> fixed_pose_overlap;
  id<MTLComputePipelineState> fixed_pose_color;
  id<MTLComputePipelineState> overlay;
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
  gpu.self_color = pipeline(gpu.device, library, @"self_color");
  gpu.fixed_pose_overlap = pipeline(gpu.device, library, @"fixed_pose_overlap");
  gpu.fixed_pose_color = pipeline(gpu.device, library, @"fixed_pose_color");
  gpu.overlay = pipeline(gpu.device, library, @"overlay");
  return gpu;
}

Gpu &gpu() {
  static Gpu instance = make_gpu();
  return instance;
}

using Points = nb::ndarray<const float, nb::numpy, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
using Offsets = nb::ndarray<const uint32_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Poses = nb::ndarray<const float, nb::numpy, nb::shape<-1, -1, 3, 4>, nb::c_contig, nb::device::cpu>;
using Flags = nb::ndarray<const uint8_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Values = nb::ndarray<const float, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Array = nb::ndarray<nb::numpy, T>;
using FloatArray = Array<float>;

id<MTLBuffer> buffer(size_t bytes) {
  if (bytes > gpu().device.maxBufferLength)
    throw std::invalid_argument("batch buffer exceeds Metal maxBufferLength");
  id<MTLBuffer> buf = [gpu().device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("Metal buffer allocation failed");
  return buf;
}

id<MTLBuffer> upload(const void *data, size_t bytes) {
  // Metal has no empty buffers, and a shape set read without colors has no features.
  if (bytes == 0) return buffer(sizeof(float) * 4);
  if (bytes > gpu().device.maxBufferLength)
    throw std::invalid_argument("batch buffer exceeds Metal maxBufferLength");
  id<MTLBuffer> buf =
      [gpu().device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("Metal buffer upload failed");
  return buf;
}

template <typename T = float>
Array<T> to_numpy(id<MTLBuffer> buffer, std::initializer_list<size_t> shape) {
  size_t size = 1;
  for (size_t s : shape) size *= s;
  T *data = new T[size];
  std::memcpy(data, buffer.contents, size * sizeof(T));
  nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<T *>(p); });
  return Array<T>(data, shape, owner);
}

void dispatch_simdgroups(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                         NSUInteger groups_x, NSUInteger groups_y = 1) {
  [encoder setComputePipelineState:state];
  NSUInteger width = state.maxTotalThreadsPerThreadgroup / kSimdWidth * kSimdWidth;
  [encoder dispatchThreads:MTLSizeMake(groups_x * kSimdWidth, groups_y, 1)
      threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

void run(void (^encode)(id<MTLComputeCommandEncoder>)) {
  id<MTLCommandBuffer> command = [gpu().queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  encode(encoder);
  [encoder endEncoding];
  [command commit];
  {
    nb::gil_scoped_release release;
    [command waitUntilCompleted];
  }
  if (command.error)
    throw std::runtime_error(std::string("GPU command failed: ") +
                             command.error.localizedDescription.UTF8String);
}

class Shapes {
 public:
  Shapes(Points atoms, Offsets offsets, Points features, Offsets feature_offsets)
      : count_(offsets.shape(0) - 1),
        atoms_(upload(atoms.data(), atoms.nbytes())),
        offsets_(upload(offsets.data(), offsets.nbytes())),
        features_(upload(features.data(), features.nbytes())),
        feature_offsets_(upload(feature_offsets.data(), feature_offsets.nbytes())) {
    if (offsets.shape(0) < 2)
      throw std::invalid_argument("need at least one conformer");
    if (feature_offsets.shape(0) != offsets.shape(0))
      throw std::invalid_argument("need one feature offset per atom offset");
  }

  FloatArray self_overlap() const { return self_sum(gpu().self_overlap, atoms_, offsets_); }

  FloatArray self_color() const { return self_sum(gpu().self_color, features_, feature_offsets_); }

  std::tuple<FloatArray, FloatArray> score(const Shapes &query, Poses poses) const {
    if (poses.shape(0) != query.count_ || poses.shape(1) != count_)
      throw std::invalid_argument("need one pose per query and database conformer pair");
    size_t total = query.count_ * count_;
    id<MTLBuffer> pose_buffer = upload(poses.data(), poses.nbytes());
    id<MTLBuffer> overlap = buffer(total * sizeof(float));
    id<MTLBuffer> color = buffer(total * sizeof(float));
    run(^(id<MTLComputeCommandEncoder> encoder) {
      fixed_pose(encoder, gpu().fixed_pose_overlap, query.atoms_, query.offsets_, query.count_,
                 atoms_, offsets_, pose_buffer, overlap);
      fixed_pose(encoder, gpu().fixed_pose_color, query.features_, query.feature_offsets_,
                 query.count_, features_, feature_offsets_, pose_buffer, color);
    });
    return {to_numpy(overlap, {query.count_, count_}), to_numpy(color, {query.count_, count_})};
  }

  std::tuple<FloatArray, FloatArray, FloatArray, Array<uint32_t>, Array<uint32_t>> overlay(
      const Shapes &query, Flags query_degenerate, Flags db_degenerate, Values query_self,
      Values db_self) const {
    if (query_degenerate.shape(0) != query.count_)
      throw std::invalid_argument("need one degenerate flag per query conformer");
    if (db_degenerate.shape(0) != count_)
      throw std::invalid_argument("need one degenerate flag per database conformer");
    if (query_self.shape(0) != query.count_)
      throw std::invalid_argument("need one self overlap per query conformer");
    if (db_self.shape(0) != count_)
      throw std::invalid_argument("need one self overlap per database conformer");
    size_t total = query.count_ * count_;
    id<MTLBuffer> q_flags = upload(query_degenerate.data(), query_degenerate.nbytes());
    id<MTLBuffer> d_flags = upload(db_degenerate.data(), db_degenerate.nbytes());
    id<MTLBuffer> q_self = upload(query_self.data(), query_self.nbytes());
    id<MTLBuffer> d_self = upload(db_self.data(), db_self.nbytes());
    id<MTLBuffer> overlap = buffer(total * sizeof(float));
    id<MTLBuffer> color = buffer(total * sizeof(float));
    id<MTLBuffer> poses = buffer(total * 12 * sizeof(float));
    id<MTLBuffer> evaluations = buffer(total * sizeof(uint32_t));
    id<MTLBuffer> steps = buffer(total * sizeof(uint32_t));
    uint32_t n_db = count_;
    run(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setBuffer:query.atoms_ offset:0 atIndex:0];
      [encoder setBuffer:query.offsets_ offset:0 atIndex:1];
      [encoder setBuffer:atoms_ offset:0 atIndex:2];
      [encoder setBuffer:offsets_ offset:0 atIndex:3];
      [encoder setBuffer:q_flags offset:0 atIndex:4];
      [encoder setBuffer:d_flags offset:0 atIndex:5];
      [encoder setBuffer:q_self offset:0 atIndex:6];
      [encoder setBuffer:d_self offset:0 atIndex:7];
      [encoder setBuffer:overlap offset:0 atIndex:8];
      [encoder setBuffer:poses offset:0 atIndex:9];
      [encoder setBuffer:evaluations offset:0 atIndex:10];
      [encoder setBuffer:steps offset:0 atIndex:11];
      [encoder setBytes:&n_db length:sizeof(n_db) atIndex:12];
      dispatch_simdgroups(encoder, gpu().overlay, count_, query.count_);
      fixed_pose(encoder, gpu().fixed_pose_color, query.features_, query.feature_offsets_,
                 query.count_, features_, feature_offsets_, poses, color);
    });
    return {to_numpy(overlap, {query.count_, count_}), to_numpy(color, {query.count_, count_}),
            to_numpy(poses, {query.count_, count_, 3, 4}),
            to_numpy<uint32_t>(evaluations, {query.count_, count_}),
            to_numpy<uint32_t>(steps, {query.count_, count_})};
  }

 private:
  FloatArray self_sum(id<MTLComputePipelineState> state, id<MTLBuffer> points,
                      id<MTLBuffer> offsets) const {
    id<MTLBuffer> out = buffer(count_ * sizeof(float));
    run(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setBuffer:points offset:0 atIndex:0];
      [encoder setBuffer:offsets offset:0 atIndex:1];
      [encoder setBuffer:out offset:0 atIndex:2];
      dispatch_simdgroups(encoder, state, count_);
    });
    return to_numpy(out, {count_});
  }

  void fixed_pose(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                  id<MTLBuffer> query, id<MTLBuffer> query_offsets, size_t query_count,
                  id<MTLBuffer> points, id<MTLBuffer> offsets, id<MTLBuffer> poses,
                  id<MTLBuffer> out) const {
    uint32_t n_db = count_;
    [encoder setBuffer:query offset:0 atIndex:0];
    [encoder setBuffer:query_offsets offset:0 atIndex:1];
    [encoder setBuffer:points offset:0 atIndex:2];
    [encoder setBuffer:offsets offset:0 atIndex:3];
    [encoder setBuffer:poses offset:0 atIndex:4];
    [encoder setBuffer:out offset:0 atIndex:5];
    [encoder setBytes:&n_db length:sizeof(n_db) atIndex:6];
    dispatch_simdgroups(encoder, state, count_, query_count);
  }

  size_t count_;
  id<MTLBuffer> atoms_;
  id<MTLBuffer> offsets_;
  id<MTLBuffer> features_;
  id<MTLBuffer> feature_offsets_;
};

}

NB_MODULE(_core, m) {
  m.def("device_name", [] { return std::string(gpu().device.name.UTF8String); });
  m.def("max_buffer_length", [] { return static_cast<size_t>(gpu().device.maxBufferLength); });
  nb::class_<Shapes>(m, "Shapes")
      .def(nb::init<Points, Offsets, Points, Offsets>())
      .def("self_overlap", &Shapes::self_overlap)
      .def("self_color", &Shapes::self_color)
      .def("score", &Shapes::score)
      .def("overlay", &Shapes::overlay);
}
