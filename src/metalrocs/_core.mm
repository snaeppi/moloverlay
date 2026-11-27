#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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
using Coords64 = nb::ndarray<const double, nb::numpy, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Alpha64 = nb::ndarray<const double, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Int32s = nb::ndarray<const int32_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Indices64 = nb::ndarray<const int64_t, nb::numpy, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Matrix2D = nb::ndarray<const float, nb::numpy, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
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

Array<int32_t> argmax_by_group(Matrix2D values, Int32s groups, uint32_t n_groups) {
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
  const float *val_ptr = values.data();

  {
    nb::gil_scoped_release release;
    std::vector<float> best_val(n_groups);
    for (size_t q = 0; q < q_count; ++q) {
      const float *row = val_ptr + q * n;
      int32_t *best_idx = out_ptr + q * n_groups;
      std::fill(best_idx, best_idx + n_groups, -1);
      for (size_t k = 0; k < n; ++k) {
        int32_t g = grp[k];
        float v = row[k];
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

template <typename T = float>
Array<T> to_numpy(id<MTLBuffer> buffer, std::initializer_list<size_t> shape) {
  size_t size = 1;
  for (size_t s : shape) size *= s;
  T *data = nullptr;
  Array<T> out = alloc_array(shape, data);
  std::memcpy(data, buffer.contents, size * sizeof(T));
  return out;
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

struct SearchParams {
  uint32_t n_db;
  float opt_param;
};

class Shapes {
 public:
  Shapes(Points atoms, Offsets offsets, Points features, Offsets feature_offsets) {
    if (offsets.shape(0) < 2)
      throw std::invalid_argument("need at least one conformer");
    size_t count = offsets.shape(0) - 1;
    if (feature_offsets.shape(0) != offsets.shape(0))
      throw std::invalid_argument("need one feature offset per atom offset");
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

    std::vector<uint32_t> masks(count, 0);
    if (features.shape(0) > 0) {
      const float *f_ptr = features.data();
      for (size_t k = 0; k < count; ++k) {
        uint32_t mask = 0;
        for (size_t i = fo_ptr[k]; i < fo_ptr[k + 1]; ++i) {
          int t = static_cast<int>(f_ptr[4 * i + 3]);
          if (t < 1 || t > 31)
            throw std::invalid_argument("feature type must be in [1, 31]");
          mask |= (1u << t);
        }
        masks[k] = mask;
      }
    }

    count_ = count;
    atoms_ = upload(atoms.data(), atoms.nbytes());
    offsets_ = upload(o_ptr, offsets.nbytes());
    features_ = upload(features.data(), features.nbytes());
    feature_offsets_ = upload(fo_ptr, feature_offsets.nbytes());
    feature_mask_ = upload(masks.data(), masks.size() * sizeof(uint32_t));
  }

  FloatArray self_overlap() const {
    FloatArray out = self_sum(gpu().self_overlap, atoms_, offsets_);
    const float *vals = out.data();
    for (size_t k = 0; k < count_; ++k) {
      if (!std::isfinite(vals[k]) || !(vals[k] > 0.0f))
        throw std::invalid_argument("non-finite or non-positive conformer self-overlap");
    }
    return out;
  }

  FloatArray self_color() const {
    FloatArray out = self_sum(gpu().self_color, features_, feature_offsets_);
    const float *vals = out.data();
    for (size_t k = 0; k < count_; ++k) {
      if (!std::isfinite(vals[k]) || vals[k] < 0.0f)
        throw std::invalid_argument("non-finite or negative conformer self-color");
    }
    return out;
  }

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
      Values db_self, Values query_self_color, Values db_self_color, float opt_param) const {
    if (query_degenerate.shape(0) != query.count_)
      throw std::invalid_argument("need one degenerate flag per query conformer");
    if (db_degenerate.shape(0) != count_)
      throw std::invalid_argument("need one degenerate flag per database conformer");
    if (query_self.shape(0) != query.count_)
      throw std::invalid_argument("need one self overlap per query conformer");
    if (db_self.shape(0) != count_)
      throw std::invalid_argument("need one self overlap per database conformer");
    if (query_self_color.shape(0) != query.count_)
      throw std::invalid_argument("need one self color per query conformer");
    if (db_self_color.shape(0) != count_)
      throw std::invalid_argument("need one self color per database conformer");
    size_t total = query.count_ * count_;
    id<MTLBuffer> q_flags = upload(query_degenerate.data(), query_degenerate.nbytes());
    id<MTLBuffer> d_flags = upload(db_degenerate.data(), db_degenerate.nbytes());
    id<MTLBuffer> q_self = upload(query_self.data(), query_self.nbytes());
    id<MTLBuffer> d_self = upload(db_self.data(), db_self.nbytes());
    id<MTLBuffer> q_scolor = upload(query_self_color.data(), query_self_color.nbytes());
    id<MTLBuffer> d_scolor = upload(db_self_color.data(), db_self_color.nbytes());
    id<MTLBuffer> overlap = buffer(total * sizeof(float));
    id<MTLBuffer> color = buffer(total * sizeof(float));
    id<MTLBuffer> poses = buffer(total * 12 * sizeof(float));
    id<MTLBuffer> evaluations = buffer(total * sizeof(uint32_t));
    id<MTLBuffer> steps = buffer(total * sizeof(uint32_t));
    SearchParams params{static_cast<uint32_t>(count_), opt_param};
    run(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setBuffer:query.atoms_ offset:0 atIndex:0];
      [encoder setBuffer:query.offsets_ offset:0 atIndex:1];
      [encoder setBuffer:atoms_ offset:0 atIndex:2];
      [encoder setBuffer:offsets_ offset:0 atIndex:3];
      [encoder setBuffer:q_flags offset:0 atIndex:4];
      [encoder setBuffer:d_flags offset:0 atIndex:5];
      [encoder setBuffer:q_self offset:0 atIndex:6];
      [encoder setBuffer:d_self offset:0 atIndex:7];
      [encoder setBuffer:query.features_ offset:0 atIndex:8];
      [encoder setBuffer:query.feature_offsets_ offset:0 atIndex:9];
      [encoder setBuffer:features_ offset:0 atIndex:10];
      [encoder setBuffer:feature_offsets_ offset:0 atIndex:11];
      [encoder setBuffer:q_scolor offset:0 atIndex:12];
      [encoder setBuffer:d_scolor offset:0 atIndex:13];
      [encoder setBuffer:query.feature_mask_ offset:0 atIndex:14];
      [encoder setBuffer:feature_mask_ offset:0 atIndex:15];
      [encoder setBuffer:overlap offset:0 atIndex:16];
      [encoder setBuffer:poses offset:0 atIndex:17];
      [encoder setBuffer:evaluations offset:0 atIndex:18];
      [encoder setBuffer:steps offset:0 atIndex:19];
      [encoder setBytes:&params length:sizeof(params) atIndex:20];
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
  id<MTLBuffer> feature_mask_;
};

}

NB_MODULE(_core, m) {
  m.def("device_name", [] { return std::string(gpu().device.name.UTF8String); });
  m.def("max_buffer_length", [] { return static_cast<size_t>(gpu().device.maxBufferLength); });
  m.def("prepare_conformers", &prepare_conformers);
  m.def("gather_rows", &gather_rows);
  m.def("argmax_by_group", &argmax_by_group);
  nb::class_<Shapes>(m, "Shapes")
      .def(nb::init<Points, Offsets, Points, Offsets>())
      .def("self_overlap", &Shapes::self_overlap)
      .def("self_color", &Shapes::self_color)
      .def("score", &Shapes::score)
      .def("overlay", &Shapes::overlay);
}
