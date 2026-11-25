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
