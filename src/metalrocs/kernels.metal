#include <metal_stdlib>
using namespace metal;

constant float kP2 = 2.7f * 2.7f;
constant float kCutoff2 = 4.5f * 4.5f;

// pubchem-align3d evaluates exp(x) as (1 + x/1024)^1024. That equals
// exp(1024 * log1p(x/1024)); the series below keeps float32 accurate for x > -12.
inline float pubchem_exp(float x) {
  return exp(x * (1.0f + x * (-1.0f / 2048.0f + x * (1.0f / 3145728.0f - x / 4294967296.0f))));
}

inline float pair_overlap(float4 a, float4 b) {
  float3 d = a.xyz - b.xyz;
  float d2 = dot(d, d);
  float s = a.w + b.w;
  float c = M_PI_F / s;
  float v = kP2 * c * sqrt(c) * pubchem_exp(-a.w * b.w / s * d2);
  return d2 < kCutoff2 ? v : 0.0f;
}

struct Pose {
  float4 row[3];
};

inline float3 apply(const Pose pose, float3 v) {
  return float3(dot(pose.row[0].xyz, v) + pose.row[0].w,
                dot(pose.row[1].xyz, v) + pose.row[1].w,
                dot(pose.row[2].xyz, v) + pose.row[2].w);
}

inline float overlap_sum(constant float4 *query, uint n_query,
                         device const float4 *atoms, uint begin, uint end,
                         const Pose pose, uint lane) {
  float sum = 0.0f;
  for (uint i = begin + lane; i < end; i += 32) {
    float4 a = atoms[i];
    float4 moved = float4(apply(pose, a.xyz), a.w);
    for (uint j = 0; j < n_query; ++j) sum += pair_overlap(moved, query[j]);
  }
  return simd_sum(sum);
}

kernel void self_overlap(device const float4 *atoms [[buffer(0)]],
                         device const uint *offsets [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         uint gid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid / 32;
  uint begin = offsets[k], end = offsets[k + 1];
  float sum = 0.0f;
  for (uint i = begin + lane; i < end; i += 32) {
    float4 a = atoms[i];
    for (uint j = begin; j < end; ++j) sum += pair_overlap(a, atoms[j]);
  }
  sum = simd_sum(sum);
  if (lane == 0) out[k] = sum;
}

kernel void fixed_pose_overlap(constant float4 *query [[buffer(0)]],
                               constant uint &n_query [[buffer(1)]],
                               device const float4 *atoms [[buffer(2)]],
                               device const uint *offsets [[buffer(3)]],
                               device const Pose *poses [[buffer(4)]],
                               device float *out [[buffer(5)]],
                               uint gid [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid / 32;
  float sum = overlap_sum(query, n_query, atoms, offsets[k], offsets[k + 1], poses[k], lane);
  if (lane == 0) out[k] = sum;
}
