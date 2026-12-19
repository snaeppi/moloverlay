#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nb = nanobind;

namespace {

const char kKernelSource[] = {
#embed "kernels.metal"
    , 0};

constexpr NSUInteger kSimdWidth = 32;
constexpr uint32_t kSpecExact = 1u << 0;
constexpr uint32_t kSpecWeightedAtoms = 1u << 1;
constexpr uint32_t kSpecHasExclusions = 1u << 2;
constexpr uint32_t kSpecHasClashPenalty = 1u << 3;
constexpr uint32_t kSpecCustomColor = 1u << 4;
constexpr uint32_t kSpecColorGradient = 1u << 5;
constexpr uint32_t kSpecCustomStarts = 1u << 6;
constexpr uint32_t kSpecJointColor = 1u << 7;

std::string error_text(NSError *error) {
  return error && error.localizedDescription ? error.localizedDescription.UTF8String : "unknown error";
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                     NSString *name) {
  NSError *error = nil;
  id<MTLFunction> function = [library newFunctionWithName:name];
  if (!function)
    throw std::runtime_error(std::string("missing Metal function: ") + name.UTF8String);
  id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function
                                                                            error:&error];
  if (!state)
    throw std::runtime_error("pipeline failed: " + error_text(error));
  return state;
}

id<MTLComputePipelineState> specialized_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                 NSString *name, uint32_t key) {
  @autoreleasepool {
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    bool exact = (key & kSpecExact) != 0u;
    bool weighted = (key & kSpecWeightedAtoms) != 0u;
    bool has_exclusions = (key & kSpecHasExclusions) != 0u;
    bool has_clash_penalty = (key & kSpecHasClashPenalty) != 0u;
    bool custom_color = (key & kSpecCustomColor) != 0u;
    bool color_gradient = (key & kSpecColorGradient) != 0u;
    bool custom_starts = (key & kSpecCustomStarts) != 0u;
    bool joint_color = (key & kSpecJointColor) != 0u;
    [values setConstantValue:&exact type:MTLDataTypeBool atIndex:0];
    [values setConstantValue:&weighted type:MTLDataTypeBool atIndex:1];
    [values setConstantValue:&has_exclusions type:MTLDataTypeBool atIndex:2];
    [values setConstantValue:&has_clash_penalty type:MTLDataTypeBool atIndex:3];
    [values setConstantValue:&custom_color type:MTLDataTypeBool atIndex:4];
    [values setConstantValue:&color_gradient type:MTLDataTypeBool atIndex:5];
    [values setConstantValue:&custom_starts type:MTLDataTypeBool atIndex:6];
    [values setConstantValue:&joint_color type:MTLDataTypeBool atIndex:7];
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name
                                             constantValues:values
                                                      error:&error];
    if (!function)
      throw std::runtime_error("function specialization failed: " + error_text(error));
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function
                                                                              error:&error];
    if (!state)
      throw std::runtime_error("pipeline failed: " + error_text(error));
    return state;
  }
}

struct Gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  id<MTLComputePipelineState> self_overlap;
  id<MTLComputePipelineState> self_color;
  id<MTLComputePipelineState> esp_self;
  id<MTLComputePipelineState> esp_score;
  std::mutex pipeline_mutex;
  std::unordered_map<uint32_t, id<MTLComputePipelineState>> score_pipelines;
  std::unordered_map<uint32_t, id<MTLComputePipelineState>> overlay_pipelines;
  std::unordered_map<uint32_t, id<MTLComputePipelineState>> overlay_partial_pipelines;
  std::unordered_map<uint32_t, id<MTLComputePipelineState>> overlay_reduce_pipelines;

  id<MTLComputePipelineState> cached_pipeline(
      std::unordered_map<uint32_t, id<MTLComputePipelineState>> &cache, NSString *name,
      uint32_t key) {
    std::lock_guard<std::mutex> lock(pipeline_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    id<MTLComputePipelineState> state = specialized_pipeline(device, library, name, key);
    cache.emplace(key, state);
    return state;
  }

  id<MTLComputePipelineState> score_pipeline(uint32_t key) {
    return cached_pipeline(score_pipelines, @"score_pair", key);
  }

  id<MTLComputePipelineState> overlay_pipeline(uint32_t key) {
    return cached_pipeline(overlay_pipelines, @"overlay", key);
  }

  id<MTLComputePipelineState> overlay_partial_pipeline(uint32_t key) {
    return cached_pipeline(overlay_partial_pipelines, @"overlay_partial", key);
  }

  id<MTLComputePipelineState> overlay_reduce_pipeline(uint32_t key) {
    return cached_pipeline(overlay_reduce_pipelines, @"overlay_reduce", key);
  }
};

std::unique_ptr<Gpu> make_gpu() {
  auto gpu = std::make_unique<Gpu>();
  gpu->device = MTLCreateSystemDefaultDevice();
  if (!gpu->device) throw std::runtime_error("no Metal device");
  gpu->queue = [gpu->device newCommandQueue];
  NSError *error = nil;
  gpu->library = [gpu->device newLibraryWithSource:@(kKernelSource)
                                           options:nil
                                             error:&error];
  if (!gpu->library)
    throw std::runtime_error(std::string("Metal compile failed: ") +
                             error.localizedDescription.UTF8String);
  gpu->self_overlap = pipeline(gpu->device, gpu->library, @"self_overlap");
  gpu->self_color = pipeline(gpu->device, gpu->library, @"self_color");
  gpu->esp_self = pipeline(gpu->device, gpu->library, @"esp_self");
  gpu->esp_score = pipeline(gpu->device, gpu->library, @"esp_score");
  gpu->score_pipelines.emplace(0u, specialized_pipeline(gpu->device, gpu->library, @"score_pair", 0u));
  gpu->overlay_pipelines.emplace(0u, specialized_pipeline(gpu->device, gpu->library, @"overlay", 0u));
  return gpu;
}

Gpu &gpu() {
  static std::unique_ptr<Gpu> instance = make_gpu();
  return *instance;
}

using Points = nb::ndarray<const float, nb::numpy, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
using Offsets = nb::ndarray<const uint32_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Frames = nb::ndarray<const float, nb::numpy, nb::shape<-1, 4, 4>, nb::c_contig, nb::device::cpu>;
using FeatureParams = nb::ndarray<const float, nb::numpy, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using Exclusions = nb::ndarray<const float, nb::numpy, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu>;
using PoseRows = nb::ndarray<const float, nb::numpy, nb::shape<-1, 3, 4>, nb::c_contig, nb::device::cpu>;
using BoolFlags = nb::ndarray<const bool, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Values = nb::ndarray<const float, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Coords64 = nb::ndarray<const double, nb::numpy, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Alpha64 = nb::ndarray<const double, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Int32s = nb::ndarray<const int32_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Indices64 = nb::ndarray<const int64_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Matrix2D = nb::ndarray<const float, nb::numpy, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using Matrix2D64 = nb::ndarray<const double, nb::numpy, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Array = nb::ndarray<nb::numpy, T>;
using FloatArray = Array<float>;

constexpr float kQratThreshold = 0.7225f;

void eigen_sym3(const double A[3][3], double d[3], double Q[3][3]) {
  double scale = std::max({std::abs(A[0][0]), std::abs(A[1][0]), std::abs(A[2][0]),
                           std::abs(A[1][1]), std::abs(A[2][1]), std::abs(A[2][2])});
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) Q[r][c] = (r == c) ? 1.0 : 0.0;
  if (!(scale > 0.0) || !std::isfinite(scale)) {
    d[0] = d[1] = d[2] = 0.0;
    return;
  }

  bool subnormal = scale < std::numeric_limits<double>::min();
  int exp = 0;
  double a00, a10, a20, a11, a21, a22;
  if (subnormal) {
    std::frexp(scale, &exp);
    a00 = std::ldexp(A[0][0], -exp);
    a10 = std::ldexp(A[1][0], -exp);
    a20 = std::ldexp(A[2][0], -exp);
    a11 = std::ldexp(A[1][1], -exp);
    a21 = std::ldexp(A[2][1], -exp);
    a22 = std::ldexp(A[2][2], -exp);
  } else {
    double inv = 1.0 / scale;
    a00 = A[0][0] * inv;
    a10 = A[1][0] * inv;
    a20 = A[2][0] * inv;
    a11 = A[1][1] * inv;
    a21 = A[2][1] * inv;
    a22 = A[2][2] * inv;
  }
  double e[2] = {0.0, 0.0};
  d[0] = a00;
  if (a20 == 0.0) {
    e[0] = a10;
    d[1] = a11;
    d[2] = a22;
    e[1] = a21;
  } else {
    double beta = std::hypot(a10, a20);
    if (a10 > 0.0) beta = -beta;
    double v1 = a20 / (a10 - beta);
    double h = (beta - a10) / beta;
    double w0 = h * (a11 + a21 * v1);
    double w1 = h * (a21 + a22 * v1);
    double k = 0.5 * h * (w0 + w1 * v1);
    double p0 = w0 - k;
    double p1 = w1 - k * v1;
    d[1] = a11 - 2.0 * p0;
    d[2] = a22 - 2.0 * p1 * v1;
    e[0] = beta;
    e[1] = a21 - p0 * v1 - p1;
    Q[1][1] = 1.0 - h;
    Q[1][2] = -h * v1;
    Q[2][1] = -h * v1;
    Q[2][2] = 1.0 - h * v1 * v1;
  }

  const double eps = std::numeric_limits<double>::epsilon();
  int end = 2;
  for (int iter = 0; iter < 90; ++iter) {
    while (end > 0 && std::abs(e[end - 1]) <= eps * (std::abs(d[end - 1]) + std::abs(d[end]))) {
      e[end - 1] = 0.0;
      --end;
    }
    if (end == 0) break;
    int start = end - 1;
    while (start > 0 && std::abs(e[start - 1]) > eps * (std::abs(d[start - 1]) + std::abs(d[start]))) {
      --start;
    }
    if (start > 0) e[start - 1] = 0.0;

    double td = 0.5 * (d[end - 1] - d[end]);
    double e_val = e[end - 1];
    double mu = d[end];
    if (td == 0.0) {
      mu -= std::abs(e_val);
    } else {
      double h = std::hypot(td, e_val);
      mu -= (e_val * e_val) / (td + (td > 0.0 ? h : -h));
    }

    double x = d[start] - mu;
    double z = e[start];
    for (int k = start; k < end; ++k) {
      double r = std::hypot(x, z);
      double c = (r == 0.0) ? 1.0 : x / r;
      double s = (r == 0.0) ? 0.0 : -z / r;
      double sdk = s * d[k] + c * e[k];
      double dkp1 = s * e[k] + c * d[k + 1];
      d[k] = c * (c * d[k] - s * e[k]) - s * (c * e[k] - s * d[k + 1]);
      d[k + 1] = s * sdk + c * dkp1;
      e[k] = c * sdk - s * dkp1;
      if (k > start) e[k - 1] = c * x - s * z;
      if (k < end - 1) {
        x = e[k];
        z = -s * e[k + 1];
        e[k + 1] = c * e[k + 1];
      }
      for (int row = 0; row < 3; ++row) {
        double qk = Q[row][k], qk1 = Q[row][k + 1];
        Q[row][k] = c * qk - s * qk1;
        Q[row][k + 1] = s * qk + c * qk1;
      }
    }
  }
  for (int i = 0; i < 3; ++i) d[i] = subnormal ? std::ldexp(d[i], exp) : d[i] * scale;
}

template <typename T>
Array<T> alloc_array(std::initializer_list<size_t> shape, T *&out_ptr) {
  size_t size = 1;
  for (size_t s : shape) size *= s;
  T *data = new T[size];
  out_ptr = data;
  nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<T *>(p); });
  return Array<T>(data, shape, owner);
}

std::tuple<FloatArray, FloatArray, FloatArray, Array<bool>> prepare_conformers(
    Coords64 atom_xyz, Alpha64 atom_alpha, Offsets atom_offsets, Coords64 feature_xyz,
    Int32s feature_types, Offsets feature_offsets) {
  if (atom_offsets.shape(0) < 2) throw std::invalid_argument("need at least one conformer");
  if (feature_offsets.shape(0) != atom_offsets.shape(0))
    throw std::invalid_argument("need one feature offset per atom offset");
  size_t n = atom_offsets.shape(0) - 1;
  size_t n_atoms_total = atom_xyz.shape(0);
  size_t n_feat_total = feature_xyz.shape(0);
  if (atom_alpha.shape(0) != n_atoms_total)
    throw std::invalid_argument("atom_alpha length must match atom_xyz");
  if (feature_types.shape(0) != n_feat_total)
    throw std::invalid_argument("feature_types length must match feature_xyz");

  const uint32_t *a_ptr = atom_offsets.data();
  const uint32_t *f_ptr = feature_offsets.data();
  std::vector<uint32_t> a_off(a_ptr, a_ptr + n + 1);
  std::vector<uint32_t> f_off(f_ptr, f_ptr + n + 1);
  if (a_off[0] != 0 || a_off[n] != n_atoms_total)
    throw std::invalid_argument("invalid atom_offsets endpoints");
  if (f_off[0] != 0 || f_off[n] != n_feat_total)
    throw std::invalid_argument("invalid feature_offsets endpoints");
  for (size_t k = 0; k < n; ++k) {
    if (a_off[k + 1] <= a_off[k])
      throw std::invalid_argument("each conformer must have at least one heavy atom");
    if (f_off[k + 1] < f_off[k])
      throw std::invalid_argument("feature_offsets must be non-decreasing");
  }

  float *out_atoms = nullptr, *out_feats = nullptr, *out_frames = nullptr;
  bool *out_degen = nullptr;
  FloatArray atoms_arr = alloc_array({n_atoms_total, 4}, out_atoms);
  FloatArray feats_arr = alloc_array({n_feat_total, 4}, out_feats);
  FloatArray frames_arr = alloc_array({n, 4, 4}, out_frames);
  Array<bool> degen_arr = alloc_array({n}, out_degen);

  const double *xyz_ptr = atom_xyz.data();
  const double *alpha_ptr = atom_alpha.data();
  const double *fxyz_ptr = n_feat_total > 0 ? feature_xyz.data() : nullptr;
  const int32_t *ftypes_ptr = n_feat_total > 0 ? feature_types.data() : nullptr;
  bool nonfinite = false;

  {
    nb::gil_scoped_release release;
    for (size_t k = 0; k < n; ++k) {
      size_t a_beg = a_off[k], a_end = a_off[k + 1];
      size_t f_beg = f_off[k], f_end = f_off[k + 1];
      size_t count = a_end - a_beg;

      double center[3] = {0.0, 0.0, 0.0};
      for (size_t i = a_beg; i < a_end; ++i) {
        center[0] += xyz_ptr[3 * i];
        center[1] += xyz_ptr[3 * i + 1];
        center[2] += xyz_ptr[3 * i + 2];
      }
      double inv_count = 1.0 / static_cast<double>(count);
      center[0] *= inv_count;
      center[1] *= inv_count;
      center[2] *= inv_count;

      double rot[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
      if (count > 1) {
        double cov[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        for (size_t i = a_beg; i < a_end; ++i) {
          double dx = xyz_ptr[3 * i] - center[0];
          double dy = xyz_ptr[3 * i + 1] - center[1];
          double dz = xyz_ptr[3 * i + 2] - center[2];
          cov[0][0] += dx * dx;
          cov[0][1] += dx * dy;
          cov[0][2] += dx * dz;
          cov[1][1] += dy * dy;
          cov[1][2] += dy * dz;
          cov[2][2] += dz * dz;
        }
        cov[1][0] = cov[0][1];
        cov[2][0] = cov[0][2];
        cov[2][1] = cov[1][2];

        double eigvals[3], Q[3][3];
        eigen_sym3(cov, eigvals, Q);
        int order[3] = {0, 1, 2};
        std::sort(order, order + 3,
                  [&](int a, int b) { return eigvals[a] > eigvals[b]; });
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) rot[r][c] = Q[c][order[r]];
        double det = rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1]) -
                     rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0]) +
                     rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0]);
        if (det < 0.0) {
          rot[2][0] = -rot[2][0];
          rot[2][1] = -rot[2][1];
          rot[2][2] = -rot[2][2];
        }
      }

      double s[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      for (size_t i = a_beg; i < a_end; ++i) {
        double dx = xyz_ptr[3 * i] - center[0];
        double dy = xyz_ptr[3 * i + 1] - center[1];
        double dz = xyz_ptr[3 * i + 2] - center[2];
        float x = static_cast<float>(rot[0][0] * dx + rot[0][1] * dy + rot[0][2] * dz);
        float y = static_cast<float>(rot[1][0] * dx + rot[1][1] * dy + rot[1][2] * dz);
        float z = static_cast<float>(rot[2][0] * dx + rot[2][1] * dy + rot[2][2] * dz);
        float a = static_cast<float>(alpha_ptr[i]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(a))
          nonfinite = true;
        out_atoms[4 * i] = x;
        out_atoms[4 * i + 1] = y;
        out_atoms[4 * i + 2] = z;
        out_atoms[4 * i + 3] = a;
        double xd = x, yd = y, zd = z;
        s[0][0] += xd * xd;
        s[0][1] += xd * yd;
        s[0][2] += xd * zd;
        s[1][1] += yd * yd;
        s[1][2] += yd * zd;
        s[2][2] += zd * zd;
      }

      for (size_t j = f_beg; j < f_end; ++j) {
        double dx = fxyz_ptr[3 * j] - center[0];
        double dy = fxyz_ptr[3 * j + 1] - center[1];
        double dz = fxyz_ptr[3 * j + 2] - center[2];
        float x = static_cast<float>(rot[0][0] * dx + rot[0][1] * dy + rot[0][2] * dz);
        float y = static_cast<float>(rot[1][0] * dx + rot[1][1] * dy + rot[1][2] * dz);
        float z = static_cast<float>(rot[2][0] * dx + rot[2][1] * dy + rot[2][2] * dz);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) nonfinite = true;
        out_feats[4 * j] = x;
        out_feats[4 * j + 1] = y;
        out_feats[4 * j + 2] = z;
        out_feats[4 * j + 3] = static_cast<float>(ftypes_ptr[j]);
        double xd = x, yd = y, zd = z;
        s[0][0] += xd * xd;
        s[0][1] += xd * yd;
        s[0][2] += xd * zd;
        s[1][1] += yd * yd;
        s[1][2] += yd * zd;
        s[2][2] += zd * zd;
      }

      float *frame = out_frames + k * 16;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          float fr = static_cast<float>(rot[c][r]);
          if (!std::isfinite(fr)) nonfinite = true;
          frame[r * 4 + c] = fr;
        }
        float fc = static_cast<float>(center[r]);
        if (!std::isfinite(fc)) nonfinite = true;
        frame[r * 4 + 3] = fc;
      }
      frame[12] = frame[13] = frame[14] = 0.0f;
      frame[15] = 1.0f;

      double tensor[3][3] = {
          {s[1][1] + s[2][2], s[0][1], s[0][2]},
          {s[0][1], s[0][0] + s[2][2], s[1][2]},
          {s[0][2], s[1][2], s[0][0] + s[1][1]},
      };
      double ev[3], unused[3][3];
      eigen_sym3(tensor, ev, unused);
      float e0 = static_cast<float>(ev[0]);
      float e1 = static_cast<float>(ev[1]);
      float e2 = static_cast<float>(ev[2]);
      float moments[3] = {e1 + e2 - e0, e0 + e2 - e1, e0 + e1 - e2};
      std::sort(moments, moments + 3, std::greater<float>());
      out_degen[k] = !(moments[1] > 0.0f) ||
                     (moments[1] / moments[0] > kQratThreshold) ||
                     (moments[2] / moments[1] > kQratThreshold);
    }
  }
  if (nonfinite) throw std::invalid_argument("prepared conformer values overflow float32 range");
  return {std::move(atoms_arr), std::move(feats_arr), std::move(frames_arr), std::move(degen_arr)};
}

std::tuple<FloatArray, Array<uint32_t>> gather_rows(Points rows, Offsets offsets, Indices64 indices) {
  if (offsets.shape(0) < 2) throw std::invalid_argument("need at least one conformer");
  size_t n = offsets.shape(0) - 1;
  size_t n_rows = rows.shape(0);
  const uint32_t *off_ptr = offsets.data();
  std::vector<uint32_t> off(off_ptr, off_ptr + n + 1);
  if (off[0] != 0 || off[n] != n_rows)
    throw std::invalid_argument("invalid offsets endpoints");
  for (size_t k = 0; k < n; ++k) {
    if (off[k + 1] < off[k])
      throw std::invalid_argument("offsets must be non-decreasing");
  }

  size_t m = indices.shape(0);
  const int64_t *idx_ptr = m > 0 ? indices.data() : nullptr;
  std::vector<int64_t> idx_vec(idx_ptr, idx_ptr + m);
  uint64_t total_rows = 0;
  for (size_t i = 0; i < m; ++i) {
    int64_t idx = idx_vec[i];
    if (idx < 0 || static_cast<size_t>(idx) >= n)
      throw std::out_of_range("conformer index out of range");
    total_rows += off[idx + 1] - off[idx];
  }
  if (total_rows > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("gathered rows exceed uint32 offset range");

  float *out_rows = nullptr;
  uint32_t *out_off = nullptr;
  FloatArray rows_arr = alloc_array({static_cast<size_t>(total_rows), 4}, out_rows);
  Array<uint32_t> off_arr = alloc_array({m + 1}, out_off);
  const float *src = n_rows > 0 ? rows.data() : nullptr;

  {
    nb::gil_scoped_release release;
    size_t cursor = 0;
    out_off[0] = 0;
    for (size_t i = 0; i < m; ++i) {
      int64_t idx = idx_vec[i];
      size_t beg = off[idx];
      size_t count = off[idx + 1] - beg;
      if (count > 0) {
        std::memcpy(out_rows + cursor * 4, src + beg * 4, count * 4 * sizeof(float));
      }
      cursor += count;
      out_off[i + 1] = static_cast<uint32_t>(cursor);
    }
  }
  return {std::move(rows_arr), std::move(off_arr)};
}

template <typename T>
Array<int32_t> argmax_by_group_impl(
    nb::ndarray<const T, nb::numpy, nb::shape<-1, -1>, nb::device::cpu> values,
    Int32s groups, uint32_t n_groups) {
  size_t q_count = values.shape(0);
  size_t n = values.shape(1);
  if (q_count == 0 || n == 0) throw std::invalid_argument("values must be non-empty");
  if (n > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("values width exceeds int32 index range");
  if (groups.shape(0) != n) throw std::invalid_argument("groups length must match values width");
  if (n_groups == 0) throw std::invalid_argument("n_groups must be positive");

  const int32_t *grp_ptr = groups.data();
  std::vector<int32_t> grp(grp_ptr, grp_ptr + n);
  std::vector<uint8_t> seen(n_groups, 0);
  for (size_t k = 0; k < n; ++k) {
    int32_t g = grp[k];
    if (g < 0 || static_cast<uint32_t>(g) >= n_groups)
      throw std::invalid_argument("group index out of range");
    seen[g] = 1;
  }
  for (uint32_t g = 0; g < n_groups; ++g) {
    if (!seen[g]) throw std::invalid_argument("every group index in [0, n_groups) must occur");
  }

  int32_t *out_ptr = nullptr;
  Array<int32_t> out = alloc_array({q_count, static_cast<size_t>(n_groups)}, out_ptr);
  const T *val_ptr = values.data();
  ptrdiff_t s0 = static_cast<ptrdiff_t>(values.stride(0));
  ptrdiff_t s1 = static_cast<ptrdiff_t>(values.stride(1));

  {
    nb::gil_scoped_release release;
    std::vector<T> best_val(n_groups);
    for (size_t q = 0; q < q_count; ++q) {
      const T *row = val_ptr + static_cast<ptrdiff_t>(q) * s0;
      int32_t *best_idx = out_ptr + q * n_groups;
      std::fill(best_idx, best_idx + n_groups, -1);
      for (size_t k = 0; k < n; ++k) {
        int32_t g = grp[k];
        T v = row[static_cast<ptrdiff_t>(k) * s1];
        if (best_idx[g] < 0 || v > best_val[g]) {
          best_val[g] = v;
          best_idx[g] = static_cast<int32_t>(k);
        }
      }
    }
  }
  return out;
}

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

using MappedInputs = std::tuple<int, size_t, size_t, size_t, size_t>;

id<MTLBuffer> upload_mapped(const void *data, size_t bytes, int fd, size_t offset) {
  if (bytes == 0) return upload(data, bytes);
  const size_t page = getpagesize();
  const size_t length = (bytes + page - 1) / page * page;
  struct stat file;
  if (length <= gpu().device.maxBufferLength && offset % page == 0 &&
      fstat(fd, &file) == 0 && S_ISREG(file.st_mode) && file.st_size >= 0 &&
      offset <= static_cast<size_t>(file.st_size) &&
      length <= static_cast<size_t>(file.st_size) - offset) {
    void *address = mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, offset);
    if (address != MAP_FAILED) {
      auto mapping = std::shared_ptr<void>(address, [length](void *p) { munmap(p, length); });
      id<MTLBuffer> buf = [gpu().device newBufferWithBytesNoCopy:address length:length
          options:MTLResourceStorageModeShared deallocator:^(void *, NSUInteger) {
            (void)mapping;
          }];
      if (buf) return buf;
    }
  }
  return upload(data, bytes);
}

template <typename T = float>
Array<T> to_numpy(id<MTLBuffer> buffer, std::initializer_list<size_t> shape) {
  nb::capsule owner((__bridge void *)buffer, [](void *p) noexcept { CFRelease(p); });
  CFRetain((__bridge CFTypeRef)buffer);
  return Array<T>(buffer.contents, shape, owner);
}

void dispatch_simdgroups(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                         NSUInteger groups_x, NSUInteger groups_y = 1, NSUInteger groups_z = 1) {
  [encoder setComputePipelineState:state];
  NSUInteger width = state.maxTotalThreadsPerThreadgroup / kSimdWidth * kSimdWidth;
  [encoder dispatchThreads:MTLSizeMake(groups_x * kSimdWidth, groups_y, groups_z)
      threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

id<MTLCommandBuffer> submit(void (^encode)(id<MTLComputeCommandEncoder>)) {
  id<MTLCommandBuffer> command = [gpu().queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  if (!encoder) throw std::runtime_error("Metal command encoder allocation failed");
  encode(encoder);
  [encoder endEncoding];
  [command commit];
  return command;
}

void wait(id<MTLCommandBuffer> command) {
  {
    nb::gil_scoped_release release;
    [command waitUntilCompleted];
  }
  if (command.error)
    throw std::runtime_error(std::string("GPU command failed: ") +
                             command.error.localizedDescription.UTF8String);
}

void run(void (^encode)(id<MTLComputeCommandEncoder>)) {
  wait(submit(encode));
}

struct alignas(16) Pose3x4 {
  float row[3][4];
};

struct EspParams {
  uint32_t n_query;
  uint32_t n_fit;
  uint32_t transform_mode;
  uint32_t transform_stride;
};

static_assert(sizeof(EspParams) == 16);

FloatArray electrostatic_score(Points query, Points fits, Offsets offsets,
                               std::optional<PoseRows> transforms = std::nullopt,
                               uint32_t transform_mode = 0, uint32_t transform_stride = 0) {
  if (query.shape(0) == 0 || query.shape(0) > UINT32_MAX || offsets.shape(0) < 2)
    throw std::invalid_argument("need one query and at least one fit conformer");
  uint32_t n_query = static_cast<uint32_t>(query.shape(0));
  size_t n_fit = offsets.shape(0) - 1;
  if (n_fit > std::numeric_limits<uint32_t>::max() / kSimdWidth)
    throw std::invalid_argument("fit count exceeds Metal dispatch range");
  if (offsets.data()[0] != 0 || offsets.data()[n_fit] != fits.shape(0))
    throw std::invalid_argument("invalid fit offsets");
  for (size_t k = 0; k < n_fit; ++k) {
    if (offsets.data()[k] >= offsets.data()[k + 1])
      throw std::invalid_argument("fit offsets must be strictly increasing");
  }
  if (transforms) {
    if (transform_mode != 1u && transform_mode != 2u)
      throw std::invalid_argument("transform_mode must be 1 or 2 when transforms are provided");
    if (transform_stride > 1u)
      throw std::invalid_argument("transform_stride must be 0 or 1");
    size_t expected_rows = transform_stride == 0u ? 1u : n_fit;
    if (transforms->shape(0) != expected_rows)
      throw std::invalid_argument("transforms row count must match transform_stride");
  } else if (transform_mode != 0u || transform_stride != 0u) {
    throw std::invalid_argument("transform_mode and transform_stride must be 0 without transforms");
  }
  @autoreleasepool {
    id<MTLBuffer> q = upload(query.data(), query.nbytes());
    id<MTLBuffer> f = upload(fits.data(), fits.nbytes());
    id<MTLBuffer> o = upload(offsets.data(), offsets.nbytes());
    id<MTLBuffer> xform = transforms ? upload(transforms->data(), transforms->nbytes()) : q;
    id<MTLBuffer> query_self = buffer(4 * sizeof(float));
    id<MTLBuffer> out = buffer(n_fit * sizeof(float));
    EspParams params{n_query, static_cast<uint32_t>(n_fit), transform_mode, transform_stride};
    run(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setBuffer:q offset:0 atIndex:0];
      [encoder setBytes:&n_query length:sizeof(n_query) atIndex:1];
      [encoder setBuffer:query_self offset:0 atIndex:2];
      dispatch_simdgroups(encoder, gpu().esp_self, 1);
      [encoder memoryBarrierWithResources:&query_self count:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:1];
      [encoder setBuffer:f offset:0 atIndex:3];
      [encoder setBuffer:o offset:0 atIndex:4];
      [encoder setBuffer:xform offset:0 atIndex:5];
      [encoder setBuffer:out offset:0 atIndex:6];
      dispatch_simdgroups(encoder, gpu().esp_score, n_fit);
    });
    return to_numpy(out, {n_fit});
  }
}

struct alignas(16) ConformerMeta {
  float self_overlap;
  float self_color;
  uint32_t feature_mask;
  uint32_t interacting_types_and_degenerate;
  Pose3x4 frame;
};

struct AtomSettings {
  uint32_t weight_flags, n_exclusions;
  float clash_weight;
};

struct alignas(16) OverlayParams {
  uint32_t n_db;
  float opt_param;
  uint32_t write_transform;
  uint32_t write_stats;
  uint32_t pre_iters, post_iters;
  uint32_t exact;
  uint32_t start_mode, start_count, start_stride;
  uint32_t color_flags, ring_type;
  AtomSettings atom;
  uint32_t out_q_offset, out_db_offset, out_stride;
  uint32_t batch_base, batch_stride, n_slices;
};

struct alignas(16) PartialBest {
  float q[4];
  float t_ov[4];
  float metric;
  float color;
  uint32_t start;
  uint32_t evaluations;
};

struct ScoreParams {
  uint32_t n_db, exact, color_flags;
  AtomSettings atom;
};

static_assert(sizeof(Pose3x4) == 48);
static_assert(sizeof(ConformerMeta) == 64);
static_assert(offsetof(ConformerMeta, frame) == 16);
static_assert(offsetof(OverlayParams, atom) == 48);
static_assert(offsetof(OverlayParams, out_q_offset) == 60);
static_assert(sizeof(OverlayParams) == 96);
static_assert(sizeof(PartialBest) == 48);

constexpr size_t kWatchdogBatchBudget = 65536;
constexpr uint32_t kMaxBatchesPerSlice = 8;
constexpr size_t kMinParallelGroups = 256;
constexpr size_t kPartialBufferLimit = 32u * 1024u * 1024u;
constexpr uint32_t kMaxSlicesPerCommand = 1024;
constexpr size_t kMaxInFlightCommands = 8;

size_t overlay_pair_capacity(bool scores_only) {
  size_t item_bytes = scores_only ? sizeof(float) : sizeof(Pose3x4);
  return std::min(static_cast<size_t>(gpu().device.maxBufferLength) / item_bytes,
                  std::numeric_limits<size_t>::max() / (16 * sizeof(float)));
}

FloatArray compose_transforms_double(const ConformerMeta *q_meta, size_t n_q,
                                     const ConformerMeta *db_meta, size_t n_db,
                                     const Pose3x4 *poses) {
  float *out_ptr = nullptr;
  FloatArray out = alloc_array({n_q, n_db, 4, 4}, out_ptr);
  {
    nb::gil_scoped_release release;
    for (size_t q = 0; q < n_q; ++q) {
      const auto &qf = q_meta[q].frame;
      for (size_t k = 0; k < n_db; ++k) {
        size_t idx = q * n_db + k;
        const auto &df = db_meta[k].frame;
        const auto &p = poses[idx];
        double r_pd[3][3];
        for (int i = 0; i < 3; ++i) {
          for (int j = 0; j < 3; ++j) {
            r_pd[i][j] = static_cast<double>(p.row[i][0]) * static_cast<double>(df.row[j][0]) +
                         static_cast<double>(p.row[i][1]) * static_cast<double>(df.row[j][1]) +
                         static_cast<double>(p.row[i][2]) * static_cast<double>(df.row[j][2]);
          }
        }
        float *dst = out_ptr + idx * 16;
        for (int i = 0; i < 3; ++i) {
          double q0 = qf.row[i][0], q1 = qf.row[i][1], q2 = qf.row[i][2];
          double r0 = q0 * r_pd[0][0] + q1 * r_pd[1][0] + q2 * r_pd[2][0];
          double r1 = q0 * r_pd[0][1] + q1 * r_pd[1][1] + q2 * r_pd[2][1];
          double r2 = q0 * r_pd[0][2] + q1 * r_pd[1][2] + q2 * r_pd[2][2];
          double r_td = r0 * static_cast<double>(df.row[0][3]) +
                        r1 * static_cast<double>(df.row[1][3]) +
                        r2 * static_cast<double>(df.row[2][3]);
          double q_tp = q0 * static_cast<double>(p.row[0][3]) +
                        q1 * static_cast<double>(p.row[1][3]) +
                        q2 * static_cast<double>(p.row[2][3]);
          double t = (static_cast<double>(qf.row[i][3]) - r_td) + q_tp;
          dst[i * 4 + 0] = static_cast<float>(r0);
          dst[i * 4 + 1] = static_cast<float>(r1);
          dst[i * 4 + 2] = static_cast<float>(r2);
          dst[i * 4 + 3] = static_cast<float>(t);
        }
        dst[12] = dst[13] = dst[14] = 0.0f;
        dst[15] = 1.0f;
      }
    }
  }
  return out;
}

FloatArray compose_refinements(const ConformerMeta *q_meta, size_t n_q, size_t n_db,
                               const Pose3x4 *deltas, const Pose3x4 *starts,
                               const uint32_t *selected, uint32_t stride) {
  float *out_ptr = nullptr;
  FloatArray out = alloc_array({n_q, n_db, 4, 4}, out_ptr);
  const Pose3x4 identity{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
  nb::gil_scoped_release release;
  for (size_t q = 0; q < n_q; ++q) {
    const auto &frame = q_meta[q].frame.row;
    for (size_t k = 0; k < n_db; ++k) {
      size_t idx = q * n_db + k;
      const auto &start = (starts ? starts[idx * stride + selected[idx]] : identity).row;
      const auto &delta = deltas[idx].row;
      // Convert R - I so an identity refinement preserves the input matrix exactly.
      double change[3][3]{};
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              change[i][j] += static_cast<double>(frame[i][a]) *
                  (static_cast<double>(delta[a][b]) - (a == b ? 1.0 : 0.0)) * frame[j][b];
            }
          }
        }
      }
      float *dst = out_ptr + idx * 16;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          double r = start[i][j];
          for (int a = 0; a < 3; ++a) r += change[i][a] * start[a][j];
          dst[i * 4 + j] = static_cast<float>(r);
        }
        double t = start[i][3];
        for (int a = 0; a < 3; ++a) {
          t += static_cast<double>(frame[i][a]) * delta[a][3] +
              change[i][a] * (static_cast<double>(start[a][3]) - frame[a][3]);
        }
        dst[i * 4 + 3] = static_cast<float>(t);
      }
      dst[12] = dst[13] = dst[14] = 0.0f;
      dst[15] = 1.0f;
    }
  }
  return out;
}

using OverlayResult = std::tuple<FloatArray, FloatArray, FloatArray, FloatArray,
                                 nb::object, nb::object, nb::object, nb::object>;

struct PendingOverlay {
  std::deque<id<MTLCommandBuffer>> commands;
  size_t n_q, n_db;
  size_t q_start, db_start;
  id<MTLBuffer> q_meta, db_meta;
  id<MTLBuffer> shape, color, overlap, color_overlap, pose, evaluations, steps, clash;
  id<MTLBuffer> starts, selected, partials;
  id<MTLEvent> event;
  uint32_t start_stride;
  bool local_start;

  OverlayResult result() const {
    for (id<MTLCommandBuffer> command : commands) {
      wait(command);
    }
    auto dims = {n_q, n_db};
    nb::object transform = nb::none();
    if (pose) {
      auto *query = static_cast<const ConformerMeta *>(q_meta.contents) + q_start;
      auto *poses = static_cast<const Pose3x4 *>(pose.contents);
      if (local_start) {
        transform = nb::cast(compose_refinements(
            query, n_q, n_db, poses, static_cast<const Pose3x4 *>(starts.contents),
            static_cast<const uint32_t *>(selected.contents), start_stride));
      } else {
        transform = nb::cast(compose_transforms_double(
            query, n_q, static_cast<const ConformerMeta *>(db_meta.contents) + db_start, n_db, poses));
      }
    }
    nb::object eval_count = evaluations ? nb::cast(to_numpy<uint32_t>(evaluations, dims)) : nb::none();
    nb::object step_count = steps ? nb::cast(to_numpy<uint32_t>(steps, dims)) : nb::none();
    return {to_numpy(shape, dims), to_numpy(color, dims), to_numpy(overlap, dims),
            to_numpy(color_overlap, dims), std::move(transform),
            std::move(eval_count), std::move(step_count),
            clash ? nb::cast(to_numpy(clash, dims)) : nb::none()};
  }
};

class Shapes {
 public:
  Shapes(Points atoms, Offsets offsets, Points features, Offsets feature_offsets, Frames frames,
         BoolFlags degenerate_axes, std::optional<Values> self_overlap,
         std::optional<Values> self_color, bool exact, std::optional<Values> color_model,
         std::optional<FeatureParams> feature_params, uint32_t ring_type, std::optional<Values> atom_weights,
         std::optional<MappedInputs> mapped_inputs)
      : exact_(exact), ring_type_(ring_type) {
    @autoreleasepool {
      if (offsets.shape(0) < 2)
        throw std::invalid_argument("need at least one conformer");
      size_t count = offsets.shape(0) - 1;
      if (feature_offsets.shape(0) != offsets.shape(0))
        throw std::invalid_argument("need one feature offset per atom offset");
      if (frames.shape(0) != count)
        throw std::invalid_argument("need one frame per conformer");
      if (degenerate_axes.shape(0) != count)
        throw std::invalid_argument("need one degenerate flag per conformer");
      if (self_overlap && self_overlap->shape(0) != count)
        throw std::invalid_argument("need one self_overlap per conformer");
      if (self_color && self_color->shape(0) != count)
        throw std::invalid_argument("need one self_color per conformer");

      if (color_model && color_model->shape(0) != 33 * 32)
        throw std::invalid_argument("invalid color model parameters");
      if (atom_weights && atom_weights->shape(0) != atoms.shape(0))
        throw std::invalid_argument("need one weight per atom");
      if (feature_params && feature_params->shape(0) != features.shape(0))
        throw std::invalid_argument("need parameters for every color feature");
      uint32_t interacting_types[32]{};
      for (uint32_t a = 1; a < 32; ++a) {
        interacting_types[a] = 1u << a;
        if (color_model) {
          interacting_types[a] = 0;
          for (uint32_t b = 1; b < 32; ++b)
            if (color_model->data()[(1 + a) * 32 + b] != 0.0f)
              interacting_types[a] |= 1u << b;
        }
      }

      const uint32_t *o_ptr = offsets.data();
      const uint32_t *fo_ptr = feature_offsets.data();
      if (o_ptr[0] != 0 || fo_ptr[0] != 0)
        throw std::invalid_argument("offsets must start at 0");
      for (size_t k = 0; k < count; ++k) {
        if (o_ptr[k] > o_ptr[k + 1] || fo_ptr[k] > fo_ptr[k + 1])
          throw std::invalid_argument("offsets must be non-decreasing");
      }
      if (o_ptr[count] > atoms.shape(0) || fo_ptr[count] > features.shape(0))
        throw std::invalid_argument("offsets exceed array length");

      const float *f_ptr = features.shape(0) > 0 ? features.data() : nullptr;
      const float *feature_params_ptr = feature_params ? feature_params->data() : nullptr;
      const float *fr_ptr = frames.data();
      const bool *deg_ptr = degenerate_axes.data();
      const float *sov_in = self_overlap ? self_overlap->data() : nullptr;
      const float *scol_in = self_color ? self_color->data() : nullptr;

      id<MTLBuffer> meta_buf = buffer(count * sizeof(ConformerMeta));
      auto *meta = static_cast<ConformerMeta *>(meta_buf.contents);
      for (size_t k = 0; k < count; ++k) {
        uint32_t mask = 0, interactions = 0;
        for (size_t i = fo_ptr[k]; i < fo_ptr[k + 1]; ++i) {
          float type = f_ptr[4 * i + 3];
          if (!(type >= 1.0f && type <= 31.0f) || static_cast<int>(type) != type)
            throw std::invalid_argument("feature type must be an integer in [1, 31]");
          if (feature_params_ptr && feature_params_ptr[2 * i] == 0.0f) continue;
          mask |= 1u << static_cast<int>(type);
          interactions |= interacting_types[static_cast<int>(type)];
        }
        if (sov_in && (!std::isfinite(sov_in[k]) || !(sov_in[k] > 0.0f)))
          throw std::invalid_argument("non-finite or non-positive conformer self-overlap");
        if (scol_in && (!std::isfinite(scol_in[k]) || scol_in[k] < 0.0f))
          throw std::invalid_argument("non-finite or negative conformer self-color");
        meta[k].self_overlap = sov_in ? sov_in[k] : 0.0f;
        meta[k].self_color = scol_in ? scol_in[k] : 0.0f;
        meta[k].feature_mask = mask;
        meta[k].interacting_types_and_degenerate = interactions | (deg_ptr[k] ? 1u : 0u);
        std::memcpy(meta[k].frame.row, fr_ptr + k * 16, 12 * sizeof(float));
      }

      count_ = count;
      if (mapped_inputs) {
        auto [fd, atom_pos, offset_pos, feature_pos, feature_offset_pos] = *mapped_inputs;
        atoms_ = upload_mapped(atoms.data(), atoms.nbytes(), fd, atom_pos);
        offsets_ = upload_mapped(o_ptr, offsets.nbytes(), fd, offset_pos);
        features_ = upload_mapped(features.data(), features.nbytes(), fd, feature_pos);
        feature_offsets_ = upload_mapped(fo_ptr, feature_offsets.nbytes(), fd, feature_offset_pos);
      } else {
        atoms_ = upload(atoms.data(), atoms.nbytes());
        offsets_ = upload(o_ptr, offsets.nbytes());
        features_ = upload(features.data(), features.nbytes());
        feature_offsets_ = upload(fo_ptr, feature_offsets.nbytes());
      }
      meta_ = meta_buf;
      if (color_model) color_model_ = upload(color_model->data(), color_model->nbytes());
      if (feature_params) feature_params_ = upload(feature_params->data(), feature_params->nbytes());
      if (atom_weights) atom_weights_ = upload(atom_weights->data(), atom_weights->nbytes());

      if (!self_overlap || !self_color) {
        id<MTLBuffer> sov_buf = self_overlap ? nil : buffer(count_ * sizeof(float));
        id<MTLBuffer> scol_buf = self_color ? nil : buffer(count_ * sizeof(float));
        run(^(id<MTLComputeCommandEncoder> encoder) {
          if (sov_buf) {
            uint32_t weighted = atom_weights_ ? 1u : 0u;
            [encoder setBytes:&weighted length:sizeof(weighted) atIndex:4];
            [encoder setBuffer:atom_weights_ ?: atoms_ offset:0 atIndex:5];
            encode_self(encoder, gpu().self_overlap, atoms_, offsets_, sov_buf);
          }
          if (scol_buf) {
            uint32_t flags = color_flags(*this);
            [encoder setBytes:&flags length:sizeof(flags) atIndex:4];
            [encoder setBuffer:feature_params_ ?: features_ offset:0 atIndex:5];
            [encoder setBuffer:color_model_ ?: features_ offset:0 atIndex:6];
            encode_self(encoder, gpu().self_color, features_, feature_offsets_, scol_buf);
          }
        });
        if (sov_buf) {
          const float *sov_gpu = static_cast<const float *>(sov_buf.contents);
          for (size_t k = 0; k < count_; ++k) {
            if (!std::isfinite(sov_gpu[k]) || !(sov_gpu[k] > 0.0f))
              throw std::invalid_argument("non-finite or non-positive conformer self-overlap");
            meta[k].self_overlap = sov_gpu[k];
          }
        }
        if (scol_buf) {
          const float *scol_gpu = static_cast<const float *>(scol_buf.contents);
          for (size_t k = 0; k < count_; ++k) {
            if (!std::isfinite(scol_gpu[k]) || scol_gpu[k] < 0.0f)
              throw std::invalid_argument("non-finite or negative conformer self-color");
            meta[k].self_color = scol_gpu[k];
          }
        }
      }
    }
  }

  FloatArray self_overlap() const {
    float *out = nullptr;
    FloatArray arr = alloc_array({count_}, out);
    const auto *meta = static_cast<const ConformerMeta *>(meta_.contents);
    for (size_t k = 0; k < count_; ++k) out[k] = meta[k].self_overlap;
    return arr;
  }

  FloatArray self_color() const {
    float *out = nullptr;
    FloatArray arr = alloc_array({count_}, out);
    const auto *meta = static_cast<const ConformerMeta *>(meta_.contents);
    for (size_t k = 0; k < count_; ++k) out[k] = meta[k].self_color;
    return arr;
  }

  std::tuple<FloatArray, FloatArray, FloatArray, FloatArray, nb::object>
  score(const Shapes &query, std::optional<Exclusions> exclusions) const {
    if (exact_ != query.exact_) throw std::invalid_argument("Gaussian modes must match");
    size_t max_items = static_cast<size_t>(gpu().device.maxBufferLength) / sizeof(float);
    if (count_ > 0 && query.count_ > max_items / count_)
      throw std::invalid_argument("batch score buffer exceeds Metal maxBufferLength");
    size_t total = query.count_ * count_;
    id<MTLBuffer> out_shape = buffer(total * sizeof(float));
    id<MTLBuffer> out_color = buffer(total * sizeof(float));
    id<MTLBuffer> out_overlap = buffer(total * sizeof(float));
    id<MTLBuffer> out_color_overlap = buffer(total * sizeof(float));
    AtomSettings atom = atom_settings(query, exclusions, 0.0f);
    id<MTLBuffer> excluded = exclusions && atom.n_exclusions
        ? upload(exclusions->data(), exclusions->nbytes()) : atoms_;
    id<MTLBuffer> out_clash = atom.n_exclusions ? buffer(total * sizeof(float)) : nil;
    uint32_t c_flags = color_flags(query);
    uint32_t spec_key = spec_flags(exact_, atom.weight_flags != 0u, atom.n_exclusions != 0u, false,
                                   c_flags != 0u);
    id<MTLComputePipelineState> state = gpu().score_pipeline(spec_key);
    ScoreParams params{static_cast<uint32_t>(count_), exact_ ? 1u : 0u, c_flags, atom};
    run(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setBuffer:query.atoms_ offset:0 atIndex:0];
      [encoder setBuffer:query.offsets_ offset:0 atIndex:1];
      [encoder setBuffer:query.features_ offset:0 atIndex:2];
      [encoder setBuffer:query.feature_offsets_ offset:0 atIndex:3];
      [encoder setBuffer:query.meta_ offset:0 atIndex:4];
      [encoder setBuffer:atoms_ offset:0 atIndex:5];
      [encoder setBuffer:offsets_ offset:0 atIndex:6];
      [encoder setBuffer:features_ offset:0 atIndex:7];
      [encoder setBuffer:feature_offsets_ offset:0 atIndex:8];
      [encoder setBuffer:meta_ offset:0 atIndex:9];
      [encoder setBuffer:out_shape offset:0 atIndex:10];
      [encoder setBuffer:out_color offset:0 atIndex:11];
      [encoder setBuffer:out_overlap offset:0 atIndex:12];
      [encoder setBytes:&params length:sizeof(params) atIndex:13];
      [encoder setBuffer:out_color_overlap offset:0 atIndex:14];
      encode_color(encoder, query, 15);
      encode_atoms(encoder, query, excluded, out_clash ?: out_overlap, 18);
      dispatch_simdgroups(encoder, state, count_, query.count_);
    });
    return {to_numpy(out_shape, {query.count_, count_}),
            to_numpy(out_color, {query.count_, count_}),
            to_numpy(out_overlap, {query.count_, count_}),
            to_numpy(out_color_overlap, {query.count_, count_}),
            out_clash ? nb::cast(to_numpy(out_clash, {query.count_, count_})) : nb::none()};
  }

  OverlayResult overlay(const Shapes &query, float opt_param, bool scores_only,
                        bool collect_stats, uint32_t pre_iters, uint32_t post_iters,
                        uint32_t start_mode, std::optional<PoseRows> poses, uint32_t start_count,
                        std::optional<Exclusions> exclusions, float clash_weight,
                        bool color_gradient = false) const {
    return submit_overlay(query, opt_param, scores_only, collect_stats, pre_iters, post_iters,
                          start_mode, poses, start_count, exclusions, clash_weight, color_gradient)
        .result();
  }

  PendingOverlay submit_overlay(const Shapes &query, float opt_param, bool scores_only,
                                bool collect_stats, uint32_t pre_iters, uint32_t post_iters,
                                uint32_t start_mode, std::optional<PoseRows> poses,
                                uint32_t start_count, std::optional<Exclusions> exclusions,
                                float clash_weight, bool color_gradient = false) const {
    return submit_overlay_range(query, 0, query.count_, 0, count_, opt_param, scores_only,
                                collect_stats, pre_iters, post_iters, start_mode, poses,
                                start_count, exclusions, clash_weight, color_gradient);
  }

  PendingOverlay submit_overlay_range(
      const Shapes &query, size_t q_start, size_t n_q, size_t db_start, size_t n_db,
      float opt_param, bool scores_only, bool collect_stats, uint32_t pre_iters,
      uint32_t post_iters, uint32_t start_mode, std::optional<PoseRows> poses,
      uint32_t start_count, std::optional<Exclusions> exclusions, float clash_weight,
      bool color_gradient = false) const {
    if (exact_ != query.exact_) throw std::invalid_argument("Gaussian modes must match");
    if (pre_iters > UINT32_MAX - post_iters)
      throw std::invalid_argument("total optimizer iterations exceed uint32 range");
    if (n_q == 0 || q_start >= query.count_ || n_q > query.count_ - q_start ||
        n_db == 0 || db_start >= count_ || n_db > count_ - db_start)
      throw std::invalid_argument("overlay range exceeds the query or database");
    if (n_db > std::numeric_limits<uint32_t>::max() / kSimdWidth ||
        n_q > std::numeric_limits<uint32_t>::max() ||
        n_q > overlay_pair_capacity(scores_only) / n_db)
      throw std::invalid_argument("batch output buffer exceeds Metal maxBufferLength");
    size_t total = n_q * n_db;

    @autoreleasepool {
      id<MTLBuffer> start_poses = meta_;
      uint32_t start_stride = 0;
      if (poses) {
        if (start_count == 0 || start_mode != 0)
          throw std::invalid_argument("invalid explicit starts");
        if (poses->shape(0) != start_count) {
          if (poses->shape(0) % start_count || poses->shape(0) / start_count != total)
            throw std::invalid_argument("need shared starts or starts for every overlay pair");
          start_stride = start_count;
        }
        start_poses = upload(poses->data(), poses->nbytes());
      } else if (start_count != 0 || start_mode > 4) {
        throw std::invalid_argument("invalid start mode or count");
      }

      id<MTLBuffer> out_shape = buffer(total * sizeof(float));
      id<MTLBuffer> out_color = buffer(total * sizeof(float));
      id<MTLBuffer> out_overlap = buffer(total * sizeof(float));
      id<MTLBuffer> out_color_overlap = buffer(total * sizeof(float));
      id<MTLBuffer> out_pose = buffer(scores_only ? sizeof(Pose3x4) : total * sizeof(Pose3x4));
      id<MTLBuffer> out_start = poses && !scores_only ? buffer(total * sizeof(uint32_t)) : nil;
      id<MTLBuffer> out_evaluations =
          buffer(collect_stats ? total * sizeof(uint32_t) : sizeof(uint32_t));
      id<MTLBuffer> out_steps =
          buffer(collect_stats ? total * sizeof(uint32_t) : sizeof(uint32_t));
      AtomSettings atom = atom_settings(query, exclusions, clash_weight);
      id<MTLBuffer> excluded = exclusions && atom.n_exclusions
          ? upload(exclusions->data(), exclusions->nbytes()) : atoms_;
      id<MTLBuffer> out_clash = atom.n_exclusions ? buffer(total * sizeof(float)) : nil;
      uint32_t c_flags = color_flags(query);
      uint32_t max_batches = max_start_batches(query, q_start, n_q, start_mode, start_count);
      bool joint_color = opt_param < 1.0f;
      bool custom_starts = start_mode != 0u || start_count != 0u || max_batches > 1u;
      uint32_t spec_key = spec_flags(exact_, atom.weight_flags != 0u, atom.n_exclusions != 0u,
                                     atom.n_exclusions != 0u && atom.clash_weight > 0.0f,
                                     c_flags != 0u, color_gradient && joint_color,
                                     custom_starts, joint_color);
      OverlayParams base_params{
          static_cast<uint32_t>(n_db), opt_param, scores_only ? 0u : 1u,
          collect_stats ? 1u : 0u, pre_iters, post_iters, exact_ ? 1u : 0u,
          start_mode, start_count, start_stride, c_flags, query.ring_type_, atom,
          0u, 0u, static_cast<uint32_t>(n_db), 0u, 1u, 1u,
      };

      std::deque<id<MTLCommandBuffer>> commands;
      id<MTLBuffer> partials = nil;
      id<MTLEvent> event = nil;

      auto enqueue = [&](id<MTLCommandBuffer> command) {
        commands.push_back(command);
        if (commands.size() > kMaxInFlightCommands) {
          id<MTLCommandBuffer> oldest = commands.front();
          commands.pop_front();
          wait(oldest);
        }
      };

      auto bind_common = ^(id<MTLComputeCommandEncoder> encoder, size_t sub_q_off, size_t sub_db_off,
                           const OverlayParams &p) {
        [encoder setBuffer:query.atoms_ offset:0 atIndex:0];
        [encoder setBuffer:query.offsets_ offset:(q_start + sub_q_off) * sizeof(uint32_t) atIndex:1];
        [encoder setBuffer:query.features_ offset:0 atIndex:2];
        [encoder setBuffer:query.feature_offsets_ offset:(q_start + sub_q_off) * sizeof(uint32_t) atIndex:3];
        [encoder setBuffer:query.meta_ offset:(q_start + sub_q_off) * sizeof(ConformerMeta) atIndex:4];
        [encoder setBuffer:atoms_ offset:0 atIndex:5];
        [encoder setBuffer:offsets_ offset:(db_start + sub_db_off) * sizeof(uint32_t) atIndex:6];
        [encoder setBuffer:features_ offset:0 atIndex:7];
        [encoder setBuffer:feature_offsets_ offset:(db_start + sub_db_off) * sizeof(uint32_t) atIndex:8];
        [encoder setBuffer:meta_ offset:(db_start + sub_db_off) * sizeof(ConformerMeta) atIndex:9];
        [encoder setBytes:&p length:sizeof(p) atIndex:16];
        [encoder setBuffer:start_poses offset:0 atIndex:18];
        encode_color(encoder, query, 19);
        encode_atoms(encoder, query, excluded, out_clash ?: out_overlap, 22);
      };

      auto bind_outputs = ^(id<MTLComputeCommandEncoder> encoder) {
        [encoder setBuffer:out_shape offset:0 atIndex:10];
        [encoder setBuffer:out_color offset:0 atIndex:11];
        [encoder setBuffer:out_overlap offset:0 atIndex:12];
        [encoder setBuffer:out_pose offset:0 atIndex:13];
        [encoder setBuffer:out_evaluations offset:0 atIndex:14];
        [encoder setBuffer:out_steps offset:0 atIndex:15];
        [encoder setBuffer:out_color_overlap offset:0 atIndex:17];
        [encoder setBuffer:out_start ?: out_steps offset:0 atIndex:26];
      };

      if (max_batches <= 1u) {
        id<MTLComputePipelineState> state = gpu().overlay_pipeline(spec_key);
        enqueue(submit(^(id<MTLComputeCommandEncoder> encoder) {
          bind_common(encoder, 0, 0, base_params);
          bind_outputs(encoder);
          dispatch_simdgroups(encoder, state, n_db, n_q);
        }));
      } else {
        size_t target_slices = std::min<size_t>(
            max_batches, std::max<size_t>(1u, (kMinParallelGroups + total - 1u) / total));
        uint32_t batch_stride = static_cast<uint32_t>(std::max<size_t>(
            1u, std::min<size_t>(kMaxBatchesPerSlice,
                                 (max_batches + target_slices - 1u) / target_slices)));
        uint32_t n_slices = (max_batches + batch_stride - 1u) / batch_stride;

        if (n_slices == 1u) {
          id<MTLComputePipelineState> state = gpu().overlay_pipeline(spec_key);
          size_t pair_budget = std::max<size_t>(1u, kWatchdogBatchBudget / max_batches);
          size_t tile_db = std::min(n_db, pair_budget);
          size_t tile_q = std::min(n_q, std::max<size_t>(1u, pair_budget / tile_db));
          for (size_t q_off = 0; q_off < n_q; q_off += tile_q) {
            size_t sub_q = std::min(tile_q, n_q - q_off);
            for (size_t db_off = 0; db_off < n_db; db_off += tile_db) {
              size_t sub_db = std::min(tile_db, n_db - db_off);
              OverlayParams p = base_params;
              p.n_db = static_cast<uint32_t>(sub_db);
              p.out_q_offset = static_cast<uint32_t>(q_off);
              p.out_db_offset = static_cast<uint32_t>(db_off);
              enqueue(submit(^(id<MTLComputeCommandEncoder> encoder) {
                bind_common(encoder, q_off, db_off, p);
                bind_outputs(encoder);
                dispatch_simdgroups(encoder, state, sub_db, sub_q);
              }));
            }
          }
        } else {
          id<MTLComputePipelineState> partial_state = gpu().overlay_partial_pipeline(spec_key);
          id<MTLComputePipelineState> reduce_state = gpu().overlay_reduce_pipeline(spec_key);
          size_t partial_limit =
              std::min<size_t>(kPartialBufferLimit, static_cast<size_t>(gpu().device.maxBufferLength));
          size_t bytes_per_pair = static_cast<size_t>(n_slices) * sizeof(PartialBest);
          if (bytes_per_pair > static_cast<size_t>(gpu().device.maxBufferLength))
            throw std::invalid_argument("start batch scratch buffer exceeds Metal maxBufferLength");
          size_t mem_pair_cap = std::max<size_t>(1u, partial_limit / bytes_per_pair);
          size_t time_pair_cap = std::max<size_t>(1u, kWatchdogBatchBudget / max_batches);
          size_t pair_budget = std::min(mem_pair_cap, time_pair_cap);
          size_t tile_db = std::min(n_db, pair_budget);
          size_t tile_q = std::min(n_q, std::max<size_t>(1u, pair_budget / tile_db));
          partials = buffer(tile_q * tile_db * bytes_per_pair);
          event = [gpu().device newEvent];
          uint64_t step = 0;

          for (size_t q_off = 0; q_off < n_q; q_off += tile_q) {
            size_t sub_q = std::min(tile_q, n_q - q_off);
            for (size_t db_off = 0; db_off < n_db; db_off += tile_db) {
              size_t sub_db = std::min(tile_db, n_db - db_off);
              size_t units_per_slice = sub_q * sub_db * static_cast<size_t>(batch_stride);
              uint32_t slices_per_cmd = static_cast<uint32_t>(std::min<size_t>(
                  kMaxSlicesPerCommand,
                  std::max<size_t>(1u, kWatchdogBatchBudget / std::max<size_t>(1u, units_per_slice))));

              for (uint32_t s_off = 0; s_off < n_slices; s_off += slices_per_cmd) {
                uint32_t sub_slices = std::min(slices_per_cmd, n_slices - s_off);
                bool final_chunk = (s_off + sub_slices) >= n_slices;
                OverlayParams p = base_params;
                p.n_db = static_cast<uint32_t>(sub_db);
                p.out_q_offset = static_cast<uint32_t>(q_off);
                p.out_db_offset = static_cast<uint32_t>(db_off);
                p.batch_base = s_off;
                p.batch_stride = batch_stride;
                p.n_slices = n_slices;

                id<MTLCommandBuffer> command = [gpu().queue commandBuffer];
                if (!command) throw std::runtime_error("Metal command buffer allocation failed");
                if (step > 0) [command encodeWaitForEvent:event value:step];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (!encoder) throw std::runtime_error("Metal command encoder allocation failed");
                bind_common(encoder, q_off, db_off, p);
                [encoder setBuffer:partials offset:0 atIndex:27];
                dispatch_simdgroups(encoder, partial_state, sub_db, sub_q, sub_slices);
                if (final_chunk) {
                  [encoder memoryBarrierWithResources:&partials count:1];
                  bind_outputs(encoder);
                  dispatch_simdgroups(encoder, reduce_state, sub_db, sub_q);
                }
                [encoder endEncoding];
                ++step;
                [command encodeSignalEvent:event value:step];
                [command commit];
                enqueue(command);
              }
            }
          }
        }
      }

      return {std::move(commands), n_q, n_db, q_start, db_start, query.meta_, meta_, out_shape,
              out_color, out_overlap, out_color_overlap, scores_only ? nil : out_pose,
              collect_stats ? out_evaluations : nil, collect_stats ? out_steps : nil, out_clash,
              poses ? start_poses : nil, out_start, partials, event, start_stride,
              poses.has_value() || start_mode == 1};
    }
  }

 private:
  static uint32_t spec_flags(bool exact, bool weighted_atoms, bool has_exclusions,
                             bool has_clash_penalty, bool custom_color,
                             bool color_gradient = false, bool custom_starts = false,
                             bool joint_color = false) {
    return (exact ? kSpecExact : 0u) | (weighted_atoms ? kSpecWeightedAtoms : 0u) |
           (has_exclusions ? kSpecHasExclusions : 0u) |
           (has_clash_penalty ? kSpecHasClashPenalty : 0u) |
           (custom_color ? kSpecCustomColor : 0u) |
           (color_gradient ? kSpecColorGradient : 0u) |
           (custom_starts ? kSpecCustomStarts : 0u) |
           (joint_color ? kSpecJointColor : 0u);
  }

  static uint32_t max_start_batches(const Shapes &query, size_t q_start, size_t n_q,
                                    uint32_t start_mode, uint32_t start_count) {
    if (start_count != 0u) return 1u + (start_count - 1u) / 16u;
    if (start_mode == 2u) {
      const uint32_t *q_off = static_cast<const uint32_t *>(query.offsets_.contents) + q_start;
      uint32_t max_atoms = 0u;
      for (size_t q = 0; q < n_q; ++q) max_atoms = std::max(max_atoms, q_off[q + 1] - q_off[q]);
      return 1u + max_atoms;
    }
    if (start_mode == 3u || start_mode == 4u) {
      const uint32_t *qf_off =
          static_cast<const uint32_t *>(query.feature_offsets_.contents) + q_start;
      uint32_t max_feats = 0u;
      for (size_t q = 0; q < n_q; ++q) max_feats = std::max(max_feats, qf_off[q + 1] - qf_off[q]);
      return 1u + max_feats;
    }
    return 1u;
  }

  uint32_t color_flags(const Shapes &query) const {
    return (color_model_ ? 1u : 0u) | (query.feature_params_ ? 2u : 0u) |
           (feature_params_ ? 4u : 0u);
  }

  void encode_color(id<MTLComputeCommandEncoder> encoder, const Shapes &query, uint32_t first) const {
    [encoder setBuffer:query.feature_params_ ?: query.features_ offset:0 atIndex:first];
    [encoder setBuffer:feature_params_ ?: features_ offset:0 atIndex:first + 1];
    [encoder setBuffer:color_model_ ?: features_ offset:0 atIndex:first + 2];
  }

  AtomSettings atom_settings(const Shapes &query, const std::optional<Exclusions> &exclusions,
                            float clash_weight) const {
    size_t count = exclusions ? exclusions->shape(0) : 0;
    if (count > UINT32_MAX || (count && query.count_ != 1))
      throw std::invalid_argument("exclusions require one query conformer");
    if (!std::isfinite(clash_weight) || clash_weight < 0 || (clash_weight > 0 && !count))
      throw std::invalid_argument("positive clash_weight requires exclusions");
    uint32_t flags = (query.atom_weights_ ? 1u : 0u) | (atom_weights_ ? 2u : 0u);
    return {flags, static_cast<uint32_t>(count), clash_weight};
  }

  void encode_atoms(id<MTLComputeCommandEncoder> encoder, const Shapes &query, id<MTLBuffer> exclusions,
                    id<MTLBuffer> out_clash, uint32_t first) const {
    [encoder setBuffer:query.atom_weights_ ?: query.atoms_ offset:0 atIndex:first];
    [encoder setBuffer:atom_weights_ ?: atoms_ offset:0 atIndex:first + 1];
    [encoder setBuffer:exclusions offset:0 atIndex:first + 2];
    [encoder setBuffer:out_clash offset:0 atIndex:first + 3];
  }

  void encode_self(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                   id<MTLBuffer> points, id<MTLBuffer> offsets, id<MTLBuffer> out) const {
    [encoder setBuffer:points offset:0 atIndex:0];
    [encoder setBuffer:offsets offset:0 atIndex:1];
    [encoder setBuffer:out offset:0 atIndex:2];
    uint32_t exact = exact_ ? 1u : 0u;
    [encoder setBytes:&exact length:sizeof(exact) atIndex:3];
    dispatch_simdgroups(encoder, state, count_);
  }

  size_t count_;
  bool exact_;
  uint32_t ring_type_;
  id<MTLBuffer> atoms_;
  id<MTLBuffer> atom_weights_;
  id<MTLBuffer> offsets_;
  id<MTLBuffer> features_;
  id<MTLBuffer> feature_offsets_;
  id<MTLBuffer> feature_params_;
  id<MTLBuffer> color_model_;
  id<MTLBuffer> meta_;
};

}

NB_MODULE(_core, m) {
  m.def("device_name", [] { return std::string(gpu().device.name.UTF8String); });
  m.def("electrostatic_score", &electrostatic_score, nb::arg("query"), nb::arg("fits"), nb::arg("offsets"),
        nb::arg("transforms") = nb::none(), nb::arg("transform_mode") = 0, nb::arg("transform_stride") = 0);
  m.def("_overlay_pair_capacity", &overlay_pair_capacity, nb::arg("scores_only"));
  m.def("_max_buffer_length", [] { return static_cast<size_t>(gpu().device.maxBufferLength); });
  m.def("prepare_conformers", &prepare_conformers, nb::arg("atom_xyz"), nb::arg("atom_alpha"),
        nb::arg("atom_offsets"), nb::arg("feature_xyz"), nb::arg("feature_types"),
        nb::arg("feature_offsets"));
  m.def("gather_rows", &gather_rows, nb::arg("rows"), nb::arg("offsets"), nb::arg("indices"));
  m.def("argmax_by_group", &argmax_by_group_impl<float>, nb::arg("values").noconvert(), nb::arg("groups"),
        nb::arg("n_groups"));
  m.def("argmax_by_group", &argmax_by_group_impl<double>, nb::arg("values").noconvert(), nb::arg("groups"),
        nb::arg("n_groups"));
  nb::class_<PendingOverlay>(m, "_PendingOverlay")
      .def("result", &PendingOverlay::result);
  nb::class_<Shapes>(m, "Shapes")
      .def(nb::init<Points, Offsets, Points, Offsets, Frames, BoolFlags, std::optional<Values>,
                    std::optional<Values>, bool, std::optional<Values>,
                    std::optional<FeatureParams>, uint32_t, std::optional<Values>,
                    std::optional<MappedInputs>>(),
           nb::arg("atoms"), nb::arg("offsets"), nb::arg("features"),
           nb::arg("feature_offsets"), nb::arg("frames"), nb::arg("degenerate_axes"),
           nb::arg("self_overlap") = nb::none(), nb::arg("self_color") = nb::none(),
           nb::arg("exact") = false, nb::arg("color_model") = nb::none(),
           nb::arg("feature_params") = nb::none(), nb::arg("ring_type") = 3,
           nb::arg("atom_weights") = nb::none(), nb::arg("mapped_inputs") = nb::none())
      .def("self_overlap", &Shapes::self_overlap)
      .def("self_color", &Shapes::self_color)
      .def("score", &Shapes::score, nb::arg("query"), nb::arg("exclusions") = nb::none())
      .def("overlay", &Shapes::overlay, nb::arg("query"), nb::arg("opt_param") = 1.0f,
           nb::arg("scores_only") = false, nb::arg("collect_stats") = false,
           nb::arg("max_preiters") = 10, nb::arg("max_postiters") = 30,
           nb::arg("start_mode") = 0, nb::arg("initial_poses") = nb::none(), nb::arg("start_count") = 0,
           nb::arg("exclusions") = nb::none(), nb::arg("clash_weight") = 0.0f,
           nb::arg("color_gradient") = false)
      .def("_submit_overlay", &Shapes::submit_overlay, nb::arg("query"), nb::arg("opt_param"),
           nb::arg("scores_only"), nb::arg("collect_stats") = false,
           nb::arg("max_preiters") = 10, nb::arg("max_postiters") = 30,
           nb::arg("start_mode") = 0, nb::arg("initial_poses") = nb::none(), nb::arg("start_count") = 0,
           nb::arg("exclusions") = nb::none(), nb::arg("clash_weight") = 0.0f,
           nb::arg("color_gradient") = false)
      .def("_submit_overlay_range", &Shapes::submit_overlay_range,
           nb::arg("query"), nb::arg("q_start"), nb::arg("n_q"), nb::arg("db_start"), nb::arg("n_db"),
           nb::arg("opt_param"), nb::arg("scores_only"), nb::arg("collect_stats") = false,
           nb::arg("max_preiters") = 10, nb::arg("max_postiters") = 30,
           nb::arg("start_mode") = 0, nb::arg("initial_poses") = nb::none(), nb::arg("start_count") = 0,
           nb::arg("exclusions") = nb::none(), nb::arg("clash_weight") = 0.0f,
           nb::arg("color_gradient") = false);
}
