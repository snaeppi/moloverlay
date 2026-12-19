#include <metal_stdlib>
using namespace metal;

constant float kP2 = 2.7f * 2.7f;
constant float kCutoff2 = 4.5f * 4.5f;
// Every color feature has radius 1.08265, so alpha = kappa / 1.08265**2.
constant float kColorAlpha = 1.99997153936f;

constant bool kExact [[function_constant(0)]];
constant bool kWeightedAtoms [[function_constant(1)]];
constant bool kHasExclusions [[function_constant(2)]];
constant bool kHasClashPenalty [[function_constant(3)]];
constant bool kCustomColor [[function_constant(4)]];
constant bool kColorGradient [[function_constant(5)]];
constant bool kCustomStarts [[function_constant(6)]];
constant bool kJointColor [[function_constant(7)]];

// pubchem-align3d evaluates exp(x) as (1 + x/1024)^1024. That equals
// exp(1024 * log1p(x/1024)); the series below keeps float32 accurate for x > -12.
inline float pubchem_exp(float x) {
  return exp(x * (1.0f + x * (-1.0f / 2048.0f + x * (1.0f / 3145728.0f - x / 4294967296.0f))));
}

inline float pair_value(float d2, float s, float inv_s, float gamma, bool exact) {
  if (exact) return (kP2 * M_PI_F * sqrt(M_PI_F)) * inv_s * rsqrt(s) * exp(-gamma * d2);
  float v = (kP2 * M_PI_F * sqrt(M_PI_F)) * inv_s * rsqrt(s) * pubchem_exp(-gamma * d2);
  return d2 < kCutoff2 ? v : 0.0f;
}

inline float pair_overlap(float4 a, float4 b, bool exact) {
  float3 d = a.xyz - b.xyz;
  float s = a.w + b.w;
  float inv_s = 1.0f / s;
  return pair_value(dot(d, d), s, inv_s, a.w * b.w * inv_s, exact);
}

struct ColorParameters {
  device const float *model;
  device const float2 *query;
  device const float2 *fit;
};

inline ColorParameters color_parameters(uint flags, device const float *model,
                                        device const float2 *query, device const float2 *fit) {
  return {flags & 1u ? model : nullptr, flags & 2u ? query : nullptr, flags & 4u ? fit : nullptr};
}

inline float color_overlap_spec(float4 a, float4 b, const ColorParameters params,
                                uint i, uint j, bool exact, bool custom) {
  if (!custom) {
    return a.w == b.w
        ? pair_overlap(float4(a.xyz, kColorAlpha), float4(b.xyz, kColorAlpha), exact)
        : 0.0f;
  }
  uint at = uint(a.w), bt = uint(b.w);
  float interaction = params.model ? params.model[32 * (1 + at) + bt] : float(at == bt);
  if (interaction == 0.0f) return 0.0f;
  float2 ap = params.fit ? params.fit[i] : float2(1.0f, 0.0f);
  float2 bp = params.query ? params.query[j] : float2(1.0f, 0.0f);
  if (ap.x == 0.0f || bp.x == 0.0f) return 0.0f;
  float aa = ap.y > 0.0f ? ap.y : params.model ? params.model[at] : kColorAlpha;
  float ba = bp.y > 0.0f ? bp.y : params.model ? params.model[bt] : kColorAlpha;
  return interaction * ap.x * bp.x * pair_overlap(float4(a.xyz, aa), float4(b.xyz, ba), exact);
}

inline float color_overlap(float4 a, float4 b, const ColorParameters params,
                           uint i, uint j, bool exact) {
  return color_overlap_spec(a, b, params, i, j, exact, true);
}

struct Pose {
  float4 row[3];
};

struct ConformerMeta {
  float self_overlap;
  float self_color;
  uint feature_mask;
  uint interacting_types_and_degenerate;
  Pose frame;
};

struct AtomSettings {
  uint weight_flags, n_exclusions;
  float clash_weight;
};

struct Exclusion {
  float4 gaussian;
  float4 weights;
};

struct AtomParameters {
  device const float *query_weights;
  device const float *fit_weights;
  device const Exclusion *exclusions;
  AtomSettings settings;
  bool exact;
};

inline float weight_at(device const float *weights, uint i) {
  return weights ? weights[i] : 1.0f;
}

inline float atom_weight_at(device const float *weights, uint i, bool weighted) {
  return (weighted && weights) ? weights[i] : 1.0f;
}

struct OverlayParams {
  uint n_db;
  float opt_param;
  uint write_transform;
  uint write_stats;
  uint pre_iters, post_iters;
  uint exact;
  uint start_mode, start_count, start_stride;
  uint color_flags, ring_type;
  AtomSettings atom;
  uint out_q_offset, out_db_offset, out_stride;
  uint batch_base, batch_stride, n_slices;
};

struct PartialBest {
  float4 q;
  float4 t_ov;
  float metric;
  float color;
  uint start;
  uint evaluations;
};

struct ScoreParams {
  uint n_db, exact, color_flags;
  AtomSettings atom;
};

inline float3 apply(const Pose pose, float3 v) {
  return float3(dot(pose.row[0].xyz, v) + pose.row[0].w,
                dot(pose.row[1].xyz, v) + pose.row[1].w,
                dot(pose.row[2].xyz, v) + pose.row[2].w);
}

inline Pose relative_pose(Pose q_frame, Pose db_frame) {
  float3 c0 = float3(q_frame.row[0].x, q_frame.row[1].x, q_frame.row[2].x);
  float3 c1 = float3(q_frame.row[0].y, q_frame.row[1].y, q_frame.row[2].y);
  float3 c2 = float3(q_frame.row[0].z, q_frame.row[1].z, q_frame.row[2].z);
  float3 dt = float3(db_frame.row[0].w - q_frame.row[0].w,
                     db_frame.row[1].w - q_frame.row[1].w,
                     db_frame.row[2].w - q_frame.row[2].w);
  float3 d0 = float3(db_frame.row[0].x, db_frame.row[1].x, db_frame.row[2].x);
  float3 d1 = float3(db_frame.row[0].y, db_frame.row[1].y, db_frame.row[2].y);
  float3 d2 = float3(db_frame.row[0].z, db_frame.row[1].z, db_frame.row[2].z);
  Pose p;
  p.row[0] = float4(dot(c0, d0), dot(c0, d1), dot(c0, d2), dot(c0, dt));
  p.row[1] = float4(dot(c1, d0), dot(c1, d1), dot(c1, d2), dot(c1, dt));
  p.row[2] = float4(dot(c2, d0), dot(c2, d1), dot(c2, d2), dot(c2, dt));
  return p;
}

inline float2 add_compensated(float2 total, float value) {
#pragma clang fp reassociate(off)
  float sum = total.x + value;
  float tail = sum - total.x;
  return float2(sum, total.y + ((total.x - (sum - tail)) + (value - tail)));
}

inline Pose relative_start(Pose query, Pose fit, Pose start) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  float3 center = float3(fit.row[0].w, fit.row[1].w, fit.row[2].w);
  Pose aligned;
  for (uint i = 0; i < 3; ++i) {
    float3 r = start.row[i].xyz;
    float3 rotation = r.x * fit.row[0].xyz + r.y * fit.row[1].xyz + r.z * fit.row[2].xyz;
    float3 products = r * center;
    float3 residuals = fma(r, center, -products);
    float2 sum = float2(start.row[i].w, 0.0f);
    sum = add_compensated(sum, -query.row[i].w);
    sum = add_compensated(sum, products.x);
    sum = add_compensated(sum, products.y);
    sum = add_compensated(sum, products.z);
    float offset = sum.x + (sum.y + residuals.x + residuals.y + residuals.z);
    aligned.row[i] = float4(rotation, offset);
    query.row[i].w = 0.0f;
  }
  return relative_pose(query, aligned);
}

inline float clamped_tanimoto(float overlap, float self_sum) {
  float u = self_sum - overlap;
  return u > 0.0f ? clamp(overlap / u, 0.0f, 1.0f) : 0.0f;
}

inline float color_sum(device const float4 *q_features, uint q_begin, uint q_end,
                       device const float4 *features, uint f_begin, uint f_end,
                       const Pose pose, uint lane, bool exact, bool custom,
                       const ColorParameters params) {
  float sum = 0.0f;
  for (uint i = f_begin + lane; i < f_end; i += 32) {
    float4 moved = float4(apply(pose, features[i].xyz), features[i].w);
    for (uint j = q_begin; j < q_end; ++j)
      sum += color_overlap_spec(moved, q_features[j], params, i, j, exact, custom);
  }
  return simd_sum(sum);
}

// How the atom pairs of one conformer spread over the 32 lanes of its SIMD group.
// The query splits into `groups` strided chunks. Unit u pairs database atom u % n with
// query atoms u / n, u / n + groups, and so on, and lane l takes units l, l + 32, and so
// on. Each lane spends `steps` pair steps per evaluation, idle ones included.
struct Lanes {
  uint n, groups, steps;
  uint atom, chunk;
  uint atom_step, chunk_step;
};

// A unit applies the pose to its atom and adds its own cross product, which the benchmark
// measures at about the cost of one pair.
constant uint kUnitCost = 1;

inline Lanes lanes_of(uint n, uint n_query, uint n_exclusions, uint lane) {
  uint groups = 1, steps = 0, best = UINT_MAX;
  uint max_g = min(n_exclusions ? max(n_query, n_exclusions) : n_query, 32u);
  for (uint g = 1; g <= max_g; ++g) {
    uint rounds = (n * g + 31) / 32;
    uint chunk = (n_query + g - 1) / g + (n_exclusions ? (n_exclusions + g - 1) / g : 0u);
    if (rounds * (chunk + kUnitCost) < best) {
      best = rounds * (chunk + kUnitCost);
      groups = g;
      steps = rounds * chunk;
    }
  }
  return {n, groups, steps, lane % n, lane / n, 32 % n, 32 / n};
}

// One database atom per lane, with nothing to choose. In a kernel that runs one evaluation
// per conformer, lanes_of costs more than the pair steps it saves.
inline Lanes atom_per_lane(uint n, uint n_query, uint lane) {
  return {n, 1, (n + 31) / 32 * n_query, lane, lane < n ? 0u : 1u, 32, 0};
}

// Moves a lane from unit u to unit u + 32.
inline void advance(const Lanes lanes, thread uint &atom, thread uint &chunk) {
  atom += lanes.atom_step;
  chunk += lanes.chunk_step;
  if (atom >= lanes.n) {
    atom -= lanes.n;
    ++chunk;
  }
}

// The six unique products of the three ESP-Sim Coulomb Gaussians.
constant float kEspAmplitude[6] = {15.90600036f, 7.90696620f, 35.22906352f,
                                   5.21580206f, 3.82090774f, 238.75820253f};
constant float kEspDecay[6] = {0.02495f, 0.04539319f, 0.00247124f, 0.2513f, 0.00258662f, 0.0013f};
constant float kEspAtZero = 306.83694241f;

inline float2 esp_charges(device const float4 *points, uint n, uint lane) {
  float2 partial = 0.0f;
  for (uint i = lane; i < n; i += 32) partial += float2(points[i].w, abs(points[i].w));
  return simd_sum(partial);
}

inline float esp_exp_minus_one(float x) {
  if (x < -0.125f) return exp(x) - 1.0f;
  return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f +
             x * (1.0f / 120.0f + x / 720.0f)))));
}

struct EspParams {
  uint n_query;
  uint n_fit;
  uint transform_mode;
  uint transform_stride;
};

inline float esp_overlap_pose(device const float4 *a, uint n_a, float2 charge_a, bool move_a, Pose pose_a,
                              device const float4 *b, uint n_b, float2 charge_b, bool move_b, Pose pose_b,
                              uint lane) {
  float net_product = charge_a.x * charge_b.x;
  bool centered = abs(net_product) < 0.01f * charge_a.y * charge_b.y;
  float partial = 0.0f;
  for (uint i = lane; i < n_a; i += 32) {
    float4 ai = a[i];
    float3 pa = move_a ? apply(pose_a, ai.xyz) : ai.xyz;
    for (uint j = 0; j < n_b; ++j) {
      float4 bj = b[j];
      float3 pb = move_b ? apply(pose_b, bj.xyz) : bj.xyz;
      float3 d = pa - pb;
      float d2 = dot(d, d);
      float value = 0.0f;
      for (uint term = 0; term < 6; ++term) {
        float x = -kEspDecay[term] * d2;
        value += kEspAmplitude[term] * (centered ? esp_exp_minus_one(x) : exp(x));
      }
      partial += ai.w * bj.w * value;
    }
  }
  return simd_sum(partial) + (centered ? net_product * kEspAtZero : 0.0f);
}

kernel void esp_self(device const float4 *query [[buffer(0)]],
                     constant uint &n_query [[buffer(1)]],
                     device float4 *out [[buffer(2)]],
                     uint lane [[thread_index_in_simdgroup]]) {
  float2 charges = esp_charges(query, n_query, lane);
  Pose identity = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
  float value = esp_overlap_pose(query, n_query, charges, false, identity,
                                 query, n_query, charges, false, identity, lane);
  if (lane == 0) out[0] = float4(value, charges, 0.0f);
}

kernel void esp_score(device const float4 *query [[buffer(0)]],
                      constant EspParams &params [[buffer(1)]],
                      device const float4 *query_self [[buffer(2)]],
                      device const float4 *fits [[buffer(3)]],
                      device const uint *offsets [[buffer(4)]],
                      device const Pose *transforms [[buffer(5)]],
                      device float *out [[buffer(6)]],
                      uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid / 32;
  if (k >= params.n_fit) return;
  device const float4 *fit = fits + offsets[k];
  uint n_fit = offsets[k + 1] - offsets[k];
  float2 fit_charges = esp_charges(fit, n_fit, lane);
  float4 ref = query_self[0];
  Pose identity = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
  bool has_pose = params.transform_mode != 0u;
  bool affine_self = params.transform_mode == 2u;
  Pose pose = has_pose ? transforms[k * params.transform_stride] : identity;
  float cross_term = esp_overlap_pose(fit, n_fit, fit_charges, has_pose, pose,
                                      query, params.n_query, ref.yz, false, identity, lane);
  float fit_self = esp_overlap_pose(fit, n_fit, fit_charges, affine_self, pose,
                                    fit, n_fit, fit_charges, affine_self, pose, lane);
  float denom = ref.x + fit_self - cross_term;
  if (lane == 0) out[k] = denom > 0.0f ? clamp(cross_term / denom, -1.0f / 3.0f, 1.0f) : 0.0f;
}

inline float overlap_sum(device const float4 *query, uint n_query,
                         device const float4 *atoms, uint begin, const Lanes lanes,
                         const Pose pose, const AtomParameters params,
                         bool exact, bool weighted) {
  float sum = 0.0f;
  for (uint i = lanes.atom, g = lanes.chunk; g < lanes.groups; advance(lanes, i, g)) {
    float4 a = atoms[begin + i];
    float4 moved = float4(apply(pose, a.xyz), a.w);
    if (!weighted) {
      for (uint j = g; j < n_query; j += lanes.groups)
        sum += pair_overlap(moved, query[j], exact);
    } else {
      float w = atom_weight_at(params.fit_weights, begin + i, true);
      for (uint j = g; j < n_query; j += lanes.groups)
        sum += w * atom_weight_at(params.query_weights, j, true) * pair_overlap(moved, query[j], exact);
    }
  }
  return simd_sum(sum);
}

inline float clash_sum(device const float4 *atoms, uint begin, const Lanes lanes, const Pose pose,
                       const AtomParameters params, bool exact, bool weighted) {
  float sum = 0.0f;
  for (uint i = lanes.atom, g = lanes.chunk; g < lanes.groups; advance(lanes, i, g)) {
    float4 atom = float4(apply(pose, atoms[begin + i].xyz), atoms[begin + i].w);
    float w = atom_weight_at(params.fit_weights, begin + i, weighted);
    for (uint j = g; j < params.settings.n_exclusions; j += lanes.groups) {
      Exclusion e = params.exclusions[j];
      sum += w * e.weights.x * pair_overlap(atom, e.gaussian, exact);
    }
  }
  return simd_sum(sum);
}

kernel void self_overlap(device const float4 *atoms [[buffer(0)]],
                         device const uint *offsets [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint &exact [[buffer(3)]],
                         constant uint &weighted [[buffer(4)]],
                         device const float *atom_weights [[buffer(5)]],
                         uint gid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid / 32;
  uint begin = offsets[k], end = offsets[k + 1];
  float sum = 0.0f;
  for (uint i = begin + lane; i < end; i += 32) {
    float4 a = atoms[i];
    float w = weighted ? atom_weights[i] : 1.0f;
    for (uint j = begin; j < end; ++j)
      sum += w * (weighted ? atom_weights[j] : 1.0f) * pair_overlap(a, atoms[j], exact != 0);
  }
  sum = simd_sum(sum);
  if (lane == 0) out[k] = sum;
}

kernel void self_color(device const float4 *features [[buffer(0)]],
                       device const uint *offsets [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint &exact [[buffer(3)]],
                       constant uint &flags [[buffer(4)]],
                       device const float2 *feature_params [[buffer(5)]],
                       device const float *model [[buffer(6)]],
                       uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  ColorParameters params = color_parameters(flags, model, feature_params, feature_params);
  uint k = gid / 32;
  uint begin = offsets[k], end = offsets[k + 1];
  float sum = 0.0f;
  for (uint i = begin + lane; i < end; i += 32) {
    float4 f = features[i];
    for (uint j = begin; j < end; ++j) sum += color_overlap(f, features[j], params, i, j, exact != 0);
  }
  sum = simd_sum(sum);
  if (lane == 0) out[k] = sum;
}

kernel void score_pair(device const float4 *query_atoms [[buffer(0)]],
                       device const uint *query_offsets [[buffer(1)]],
                       device const float4 *query_features [[buffer(2)]],
                       device const uint *query_feature_offsets [[buffer(3)]],
                       device const ConformerMeta *query_meta [[buffer(4)]],
                       device const float4 *atoms [[buffer(5)]],
                       device const uint *offsets [[buffer(6)]],
                       device const float4 *features [[buffer(7)]],
                       device const uint *feature_offsets [[buffer(8)]],
                       device const ConformerMeta *db_meta [[buffer(9)]],
                       device float *out_shape [[buffer(10)]],
                       device float *out_color [[buffer(11)]],
                       device float *out_overlap [[buffer(12)]],
                       constant ScoreParams &params [[buffer(13)]],
                       device float *out_color_overlap [[buffer(14)]],
                       device const float2 *query_feature_params [[buffer(15)]],
                       device const float2 *feature_params [[buffer(16)]],
                       device const float *color_model [[buffer(17)]],
                       device const float *query_atom_weights [[buffer(18)]],
                       device const float *atom_weights [[buffer(19)]],
                       device const Exclusion *exclusions [[buffer(20)]],
                       device float *out_clash [[buffer(21)]],
                       uint2 gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid.x / 32, q = gid.y;
  uint n_db = params.n_db;
  if (k >= n_db) return;
  ulong idx = ulong(q) * ulong(n_db) + ulong(k);
  const ConformerMeta qm = query_meta[q];
  const ConformerMeta dm = db_meta[k];
  Pose pose = relative_pose(qm.frame, dm.frame);

  uint q_begin = query_offsets[q], n_query = query_offsets[q + 1] - q_begin;
  Lanes lanes = atom_per_lane(offsets[k + 1] - offsets[k], n_query, lane);
  AtomParameters atom = {kWeightedAtoms && (params.atom.weight_flags & 1u) ? query_atom_weights + q_begin : nullptr,
                         kWeightedAtoms && (params.atom.weight_flags & 2u) ? atom_weights : nullptr,
                         exclusions, params.atom, kExact};
  float ov = overlap_sum(query_atoms + q_begin, n_query, atoms, offsets[k], lanes, pose, atom,
                         kExact, kWeightedAtoms);
  float clash = 0.0f;
  if (kHasExclusions)
    clash = clash_sum(atoms, offsets[k], lanes, pose, atom, kExact, kWeightedAtoms);

  float cv = 0.0f;
  if ((qm.feature_mask & dm.interacting_types_and_degenerate) != 0u) {
    ColorParameters color = kCustomColor
        ? color_parameters(params.color_flags, color_model, query_feature_params, feature_params)
        : ColorParameters{nullptr, nullptr, nullptr};
    cv = color_sum(query_features, query_feature_offsets[q], query_feature_offsets[q + 1],
                   features, feature_offsets[k], feature_offsets[k + 1], pose, lane,
                   kExact, kCustomColor, color);
  }
  if (lane == 0) {
    out_shape[idx] = clamped_tanimoto(ov, qm.self_overlap + dm.self_overlap);
    out_color[idx] = clamped_tanimoto(cv, qm.self_color + dm.self_color);
    out_overlap[idx] = ov;
    out_color_overlap[idx] = cv;
    if (kHasExclusions) out_clash[idx] = clash;
  }
}

// The rest of this file ports the search of pubchem-align3d
// Neighbor_Conformers (shape_neighbor.cpp).

constant float kCycle1ScoreRatio = 0.7f;

constant float kH = 0.707106781187f;
constant float4 kStarts[16] = {
    {1, 0, 0, 0},   {0, 1, 0, 0},   {0, 0, 0, 1},   {0, 0, 1, 0},
    {kH, -kH, 0, 0}, {kH, kH, 0, 0}, {0, 0, -kH, kH}, {0, 0, kH, kH},
    {kH, 0, 0, -kH}, {0, kH, kH, 0}, {kH, 0, 0, kH}, {0, -kH, kH, 0},
    {kH, 0, kH, 0}, {0, kH, 0, kH}, {0, -kH, 0, kH}, {kH, 0, -kH, 0},
};

constant float kA = 0.977659114061f;
constant float kB = 0.210196709523f;
constant float4 kNudged[4][7] = {
    {{1, 0, 0, 0}, {kA, kB, 0, 0}, {kA, -kB, 0, 0}, {kA, 0, kB, 0}, {kA, 0, -kB, 0}, {kA, 0, 0, kB}, {kA, 0, 0, -kB}},
    {{0, 1, 0, 0}, {kB, kA, 0, 0}, {kB, -kA, 0, 0}, {0, kA, kB, 0}, {0, kA, -kB, 0}, {0, kA, 0, kB}, {0, kA, 0, -kB}},
    {{0, 0, 0, 1}, {kB, 0, 0, kA}, {kB, 0, 0, -kA}, {0, kB, 0, kA}, {0, -kB, 0, kA}, {0, 0, kB, kA}, {0, 0, -kB, kA}},
    {{0, 0, 1, 0}, {kB, 0, kA, 0}, {kB, 0, -kA, 0}, {0, kB, kA, 0}, {0, -kB, kA, 0}, {0, 0, kA, kB}, {0, 0, kA, -kB}},
};

struct Rigid {
  float4 q;
  float3 t;
};

struct Gradient {
  float3 q;
  float3 t;
};

struct Overlap {
  float value;
  Gradient grad;
};

inline Pose pose_of(Rigid r) {
  float w = r.q.x, x = r.q.y, y = r.q.z, z = r.q.w;
  Pose p;
  p.row[0] = float4(w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y), r.t.x);
  p.row[1] = float4(2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x), r.t.y);
  p.row[2] = float4(2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z, r.t.z);
  return p;
}

inline Rigid rigid_of(Pose p) {
  float3 diag(p.row[0].x, p.row[1].y, p.row[2].z);
  float trace = diag.x + diag.y + diag.z;
  float4 q;
  if (trace > 0.0f) {
    q = float4(1.0f + trace, p.row[2].y - p.row[1].z,
               p.row[0].z - p.row[2].x, p.row[1].x - p.row[0].y);
  } else {
    uint i = diag.x >= max(diag.y, diag.z) ? 0 : diag.y >= diag.z ? 1 : 2;
    uint j = (i + 1) % 3, k = (i + 2) % 3;
    q[0] = p.row[k][j] - p.row[j][k];
    q[1 + i] = 1.0f + 2.0f * diag[i] - trace;
    q[1 + j] = p.row[j][i] + p.row[i][j];
    q[1 + k] = p.row[k][i] + p.row[i][k];
  }
  return {normalize(q), float3(p.row[0].w, p.row[1].w, p.row[2].w)};
}

inline Pose refinement_pose(Rigid final, Rigid start) {
  float3 a = final.q.yzw, b = -start.q.yzw;
  float4 rotation = float4(1, 0, 0, 0);
  if (!all(final.q == start.q) && !all(final.q == -start.q)) {
    rotation = normalize(float4(final.q.x * start.q.x - dot(a, b),
                                final.q.x * b + start.q.x * a + cross(a, b)));
  }
  Pose delta = pose_of({rotation, float3(0)});
  float3 t = final.t - apply(delta, start.t);
  for (uint i = 0; i < 3; ++i) delta.row[i].w = t[i];
  return delta;
}

inline Rigid compose(Rigid step, Rigid at) {
  float3 a = step.q.yzw, b = at.q.yzw;
  float4 q = normalize(float4(step.q.x * at.q.x - dot(a, b),
                             step.q.x * b + at.q.x * a + cross(a, b)));
  // The line search uses quaternion components, so keep the matrix conversion's sign rule.
  float3 magnitude = abs(q.yzw);
  float largest = magnitude.x > max(magnitude.y, magnitude.z) ? q.y
                 : magnitude.y > magnitude.z ? q.z : q.w;
  float sign_component = abs(q.x) > 0.00158113883f ? q.x : largest;
  if (sign_component < 0.0f) q = -q;
  return {q, apply(pose_of(step), at.t)};
}

inline float3 accumulate_gradient(float4 a, float4 b, float weight, bool exact, thread float &value) {
  float3 d = a.xyz - b.xyz;
  float s = a.w + b.w;
  float inv_s = 1.0f / s;
  float gamma = a.w * b.w * inv_s;
  float v = weight * pair_value(dot(d, d), s, inv_s, gamma, exact);
  value += v;
  return d * (2.0f * gamma * v);
}

inline float3 accumulate_gradient_unit(float4 a, float4 b, bool exact, thread float &value) {
  float3 d = a.xyz - b.xyz;
  float s = a.w + b.w;
  float inv_s = 1.0f / s;
  float gamma = a.w * b.w * inv_s;
  float v = pair_value(dot(d, d), s, inv_s, gamma, exact);
  value += v;
  return d * (2.0f * gamma * v);
}

struct ColorClimb {
  device const float4 *query_features;
  uint qf_begin, qf_end;
  device const float4 *features;
  uint f_begin, f_end;
  ColorParameters params;
  float shape_scale;
  float color_scale;
  uint lane;
};

inline Overlap overlap_gradient(device const float4 *query, uint n_query,
                                device const float4 *atoms, uint begin, const Lanes lanes,
                                const Pose pose, const AtomParameters params,
                                const ColorClimb color_climb,
                                bool exact, bool weighted, bool clash_penalty,
                                bool custom_color, bool color_grad) {
  float value = 0.0f;
  float3 dq = 0.0f, dt = 0.0f;
  float shape_scale = color_grad ? color_climb.shape_scale : 1.0f;
  if (!color_grad || shape_scale > 0.0f || clash_penalty) {
    for (uint i = lanes.atom, g = lanes.chunk; g < lanes.groups; advance(lanes, i, g)) {
      float4 a = float4(apply(pose, atoms[begin + i].xyz), atoms[begin + i].w);
      float w = atom_weight_at(params.fit_weights, begin + i, weighted);
      float3 pull = 0.0f;
      if (!weighted && !color_grad) {
        #pragma clang loop unroll_count(4)
        for (uint j = g; j < n_query; j += lanes.groups)
          pull += accumulate_gradient_unit(a, query[j], exact, value);
      } else if (!color_grad || shape_scale > 0.0f) {
        float sw = shape_scale * w;
        #pragma clang loop unroll_count(4)
        for (uint j = g; j < n_query; j += lanes.groups)
          pull += accumulate_gradient(a, query[j], sw * atom_weight_at(params.query_weights, j, weighted),
                                      exact, value);
      }
      if (clash_penalty) {
        #pragma clang loop unroll_count(4)
        for (uint j = g; j < params.settings.n_exclusions; j += lanes.groups) {
          Exclusion e = params.exclusions[j];
          pull += accumulate_gradient(a, e.gaussian, -params.settings.clash_weight * w * e.weights.x,
                                      exact, value);
        }
      }
      dq += 2.0f * cross(a.xyz, pull);
      dt += pull;
    }
  }
  if (color_grad && color_climb.color_scale > 0.0f) {
    for (uint i = color_climb.f_begin + color_climb.lane; i < color_climb.f_end; i += 32) {
      float4 f = color_climb.features[i];
      float3 moved = apply(pose, f.xyz);
      uint at = uint(f.w);
      float2 ap = (custom_color && color_climb.params.fit)
          ? color_climb.params.fit[i] : float2(1.0f, 0.0f);
      if (custom_color && ap.x == 0.0f) continue;
      float aa = (custom_color && ap.y > 0.0f) ? ap.y
               : (custom_color && color_climb.params.model) ? color_climb.params.model[at] : kColorAlpha;
      float4 a_feat = float4(moved, aa);
      float3 fpull = 0.0f;
      for (uint j = color_climb.qf_begin; j < color_climb.qf_end; ++j) {
        float4 qf = color_climb.query_features[j];
        uint bt = uint(qf.w);
        float interaction = (custom_color && color_climb.params.model)
            ? color_climb.params.model[32 * (1 + at) + bt] : float(at == bt);
        if (interaction == 0.0f) continue;
        float2 bp = (custom_color && color_climb.params.query)
            ? color_climb.params.query[j] : float2(1.0f, 0.0f);
        if (custom_color && bp.x == 0.0f) continue;
        float ba = (custom_color && bp.y > 0.0f) ? bp.y
                 : (custom_color && color_climb.params.model) ? color_climb.params.model[bt] : kColorAlpha;
        fpull += accumulate_gradient(
            a_feat, float4(qf.xyz, ba),
            color_climb.color_scale * interaction * ap.x * bp.x, exact, value);
      }
      dq += 2.0f * cross(moved, fpull);
      dt += fpull;
    }
  }
  float4 head = simd_sum(float4(value, dq));
  return {head.x, {head.yzw, simd_sum(dt)}};
}

inline float max_abs(float3 v) { return max(max(abs(v.x), abs(v.y)), abs(v.z)); }

inline float3 clamp_step(float3 step, float limit) {
  float largest = max_abs(step);
  return largest > limit ? select(step, step * (limit / largest), abs(step) > limit) : step;
}

inline float3 bracket(float3 now, float3 before, float3 g, float3 old_g, float size) {
  float3 step = (now * abs(old_g) + before * abs(g)) / (abs(old_g) + abs(g)) - now;
  float3 limit = size * g;
  return select(step, step * abs(limit / step), abs(step) > abs(limit));
}

inline float3 first_step(float3 now, float3 before, float3 g, float3 old_g, float size) {
  return select(size * g, bracket(now, before, g, old_g, size), signbit(g) != signbit(old_g));
}

inline float3 retry_step(float3 step, float3 now, float3 before, float3 g, float3 old_g,
                         float size, float fraction, float floor, float cap) {
  float3 delta = g * (step / (old_g - g));
  delta = select(delta, delta * (cap / abs(delta)),
                 abs(delta) > abs(step * fraction) && abs(delta) > floor);
  float3 next = select(step + delta, step + size * g, abs(g) > abs(old_g));
  next = select(next, size * g, abs(g) < 1.0f);
  return select(next, bracket(now, before, g, old_g, size), signbit(g) != signbit(old_g));
}

// The state one start carries from cycle 0 into cycle 1.
struct Search {
  float overlap;
  Rigid at;
  Gradient old_g;
  float qsize, tsize;
};

inline float combined_score(float shape_ov, float sum_shape,
                            float color_ov, float sum_color,
                            float opt_param) {
  float fst = clamped_tanimoto(shape_ov, sum_shape);
  float fct = clamped_tanimoto(color_ov, sum_color);
  return opt_param * (fst - fct) + fct;
}

inline float color_combined_score(float shape_ov, float sum_shape,
                                  device const float4 *q_feat, uint q_begin, uint q_end,
                                  device const float4 *features, uint f_begin, uint f_end,
                                  const Pose pose, float sum_color,
                                  float opt_param, uint lane, bool exact, bool custom,
                                  const ColorParameters params) {
  float cv = color_sum(q_feat, q_begin, q_end, features, f_begin, f_end, pose, lane,
                       exact, custom, params);
  return combined_score(shape_ov, sum_shape, cv, sum_color, opt_param);
}

inline Search start_search(device const float4 *query, uint n_query, device const float4 *atoms,
                           uint begin, const Lanes lanes, Rigid at, const AtomParameters params,
                           const ColorClimb color_climb,
                           bool exact, bool weighted, bool clash_penalty,
                           bool custom_color, bool color_grad,
                           thread uint &evaluations) {
  ++evaluations;
  Overlap start = overlap_gradient(query, n_query, atoms, begin, lanes, pose_of(at), params,
                                   color_climb, exact, weighted, clash_penalty,
                                   custom_color, color_grad);
  return {start.value, at, start.grad, -0.001f, -0.01f};
}

// Runs iterations first to last - 1 of the climb, from where search stopped.
inline Search climb(device const float4 *query, uint n_query, device const float4 *atoms,
                    uint begin, const Lanes lanes, Search search, uint first, uint last,
                    const AtomParameters params, const ColorClimb color_climb,
                    bool exact, bool weighted, bool clash_penalty,
                    bool custom_color, bool color_grad,
                    thread uint &evaluations) {
  float overlap = search.overlap, qsize = search.qsize, tsize = search.tsize;
  Rigid at = search.at, before = search.at;
  Gradient old_g = search.old_g, g = search.old_g;
  for (uint iter = first; iter < last; ++iter) {
    float3 step_q = iter == 0 ? qsize * g.q : first_step(at.q.yzw, before.q.yzw, g.q, old_g.q, qsize);
    float3 step_t = iter == 0 ? tsize * g.t : first_step(at.t, before.t, g.t, old_g.t, tsize);
    float old_overlap = overlap;
    before = at;
    old_g = g;

    bool converged = false;
    for (uint line = 0;; ++line) {
      step_t = clamp_step(step_t, 0.5f);
      step_q = clamp_step(step_q, 0.075f);
      if (max_abs(step_q) < 0.0002f && max_abs(step_t) < 0.002f) {
        overlap = old_overlap;
        converged = true;
        break;
      }
      Rigid step = {float4(sqrt(1.0f - dot(step_q, step_q)), step_q), step_t};
      Rigid trial = compose(step, at);
      Overlap o = overlap_gradient(query, n_query, atoms, begin, lanes, pose_of(trial), params,
                                   color_climb, exact, weighted, clash_penalty,
                                   custom_color, color_grad);
      ++evaluations;
      overlap = o.value;
      g = o.grad;
      if (overlap > old_overlap) {
        at = trial;
        break;
      }
      if (line == 2) {
        step_q = 0.1f * qsize * old_g.q;
        step_t = 0.1f * tsize * old_g.t;
        qsize *= 0.5f;
        tsize *= 0.5f;
      } else if (line > 3) {
        converged = true;
        at = trial;
        break;
      } else {
        step_q = retry_step(step_q, trial.q.yzw, before.q.yzw, g.q, old_g.q, qsize, 0.1f, 0.001f, 0.0005f);
        // The reference scales translation retries by the quaternion step size too.
        step_t = retry_step(step_t, trial.t, before.t, g.t, old_g.t, qsize, 0.5f, 0.01f, 0.005f);
      }
    }

    if (converged || overlap - old_overlap < 0.002f) {
      if (old_overlap > overlap) {
        overlap = old_overlap;
        at = before;
      }
      break;
    }
  }
  return {overlap, at, old_g, qsize, tsize};
}

// A Search in four float4, 64 bytes of threadgroup memory instead of the padded 96.
struct Kept {
  float4 q, t, gq, gt;
};

inline Kept pack(Search s) {
  return {s.at.q, float4(s.at.t, s.overlap), float4(s.old_g.q, s.qsize), float4(s.old_g.t, s.tsize)};
}

inline Search unpack(Kept k) {
  return {k.t.w, {k.q, k.t.xyz}, {k.gq.xyz, k.gt.xyz}, k.gq.w, k.gt.w};
}

// SIMD groups per threadgroup. The dispatch takes the pipeline's maximum, so this sets the
// threadgroup size, and each SIMD group keeps its starts in its own row of threadgroup memory.
constant uint kSimdGroups = 2;

inline PartialBest run_overlay_batches(
    device const float4 *q_atoms, uint n_query,
    device const float4 *query_features, uint qf_begin, uint qf_end,
    const ConformerMeta qm,
    device const float4 *atoms, uint begin,
    device const float4 *features, uint f_begin, uint f_end,
    const ConformerMeta dm,
    const Lanes lanes, const AtomParameters atom, const ColorParameters color,
    device const Pose *start_poses, constant OverlayParams &params,
    ulong out_idx, uint batch_begin, uint batch_end,
    uint lane, uint group,
    threadgroup Kept (&kept)[kSimdGroups][16],
    threadgroup float (&kept_score)[kSimdGroups][16]) {
  bool wide = ((qm.interacting_types_and_degenerate | dm.interacting_types_and_degenerate) & 1u) != 0u;
  float sum_self = qm.self_overlap + dm.self_overlap;
  bool shared_color = (qm.feature_mask & dm.interacting_types_and_degenerate) != 0u;
  bool use_color = kJointColor && (params.opt_param < 1.0f) && shared_color;
  float sum_color = qm.self_color + dm.self_color;
  bool climb_color = kColorGradient && use_color && (sum_color > 0.0f);
  ColorClimb color_climb = {
      query_features, qf_begin, qf_end, features, f_begin, f_end, color,
      climb_color ? params.opt_param : 1.0f,
      climb_color ? (1.0f - params.opt_param) * (sum_self / sum_color) : 0.0f,
      lane,
  };
  bool provided = kCustomStarts && (params.start_count != 0);
  bool current = kCustomStarts && (params.start_mode == 1);
  bool atom_starts = kCustomStarts && (params.start_mode == 2);
  bool feature_starts = kCustomStarts && (params.start_mode == 3 || params.start_mode == 4);
  bool ring_starts = kCustomStarts && (params.start_mode == 4);

  uint count = 0;
  Search best = {-1.0f, {float4(1, 0, 0, 0), float3(0)}};
  uint best_start = 0;
  float best_metric = -INFINITY;
  float best_color = 0.0f;
  bool has_best = false;

  uint b_begin = kCustomStarts ? batch_begin : 0u;
  uint b_end = kCustomStarts ? batch_end : 1u;
  for (uint batch = b_begin; batch < b_end; ++batch) {
    uint start_base = kCustomStarts ? batch * 16 : 0u;
    uint n_starts = !kCustomStarts ? (wide ? 16u : 4u)
                                   : provided ? min(16u, params.start_count - start_base)
                                              : current ? 1u : wide ? 16u : 4u;
    float3 anchor = 0;
    if (!provided && batch != 0) {
      float4 center = atom_starts ? q_atoms[batch - 1] : query_features[qf_begin + batch - 1];
      if (atom_starts && atom_weight_at(atom.query_weights, batch - 1, kWeightedAtoms) == 0.0f) continue;
      if (feature_starts && kCustomColor && color.query && color.query[qf_begin + batch - 1].x == 0.0f) continue;
      if (ring_starts && uint(center.w) != params.ring_type) continue;
      anchor = center.xyz;
    }
    float prelim = 0.0f;
    for (uint s = 0; s < n_starts; ++s) {
      Rigid start = {kStarts[s], anchor};
      if (provided) {
        Pose input = start_poses[out_idx * params.start_stride + start_base + s];
        start = rigid_of(relative_start(qm.frame, dm.frame, input));
      } else if (current) {
        start = rigid_of(relative_pose(qm.frame, dm.frame));
      } else if (!wide) {
        float top = -INFINITY;
        for (uint m = 0; m < 7; ++m) {
          Rigid nudged = {kNudged[s][m], anchor};
          Pose p = pose_of(nudged);
          float v = overlap_sum(q_atoms, n_query, atoms, begin, lanes, p, atom, kExact, kWeightedAtoms);
          float penalty = kHasClashPenalty
              ? atom.settings.clash_weight * clash_sum(atoms, begin, lanes, p, atom, kExact, kWeightedAtoms)
              : 0.0f;
          ++count;
          float metric = use_color
              ? color_combined_score(v, sum_self, query_features, qf_begin, qf_end, features, f_begin, f_end,
                                     p, sum_color, params.opt_param, lane, kExact, kCustomColor, color)
              : v;
          metric -= use_color ? penalty / sum_self : penalty;
          if (metric > top) {
            top = metric;
            start = nudged;
          }
        }
      }
      Search search = start_search(q_atoms, n_query, atoms, begin, lanes, start, atom, color_climb,
                                   kExact, kWeightedAtoms, kHasClashPenalty, kCustomColor,
                                   kColorGradient, count);
      search = climb(q_atoms, n_query, atoms, begin, lanes, search, 0, params.pre_iters, atom,
                     color_climb, kExact, kWeightedAtoms, kHasClashPenalty, kCustomColor,
                     kColorGradient, count);
      float score0 = clamped_tanimoto(search.overlap, sum_self);
      if (use_color) {
        Pose pose = pose_of(search.at);
        float penalty = kHasClashPenalty
            ? atom.settings.clash_weight * clash_sum(atoms, begin, lanes, pose, atom, kExact, kWeightedAtoms)
            : 0.0f;
        float shape_ov = climb_color
            ? overlap_sum(q_atoms, n_query, atoms, begin, lanes, pose, atom, kExact, kWeightedAtoms)
            : (search.overlap + penalty);
        score0 = color_combined_score(shape_ov, sum_self,
                                      query_features, qf_begin, qf_end, features, f_begin, f_end,
                                      pose, sum_color, params.opt_param, lane, kExact, kCustomColor, color)
                 - penalty / sum_self;
      }
      if (lane == 0) {
        kept[group][s] = pack(search);
        kept_score[group][s] = score0;
      }
      prelim = max(prelim, score0);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < n_starts; ++s) {
      if (prelim > 0.0f && kept_score[group][s] <= kCycle1ScoreRatio * prelim) continue;
      Search search = unpack(kept[group][s]);
      search = climb(q_atoms, n_query, atoms, begin, lanes, search,
                     params.pre_iters, params.pre_iters + params.post_iters, atom, color_climb,
                     kExact, kWeightedAtoms, kHasClashPenalty, kCustomColor, kColorGradient, count);
      float cv = 0.0f;
      float metric = search.overlap;
      float candidate_ov = search.overlap;
      if (use_color) {
        Pose pose = pose_of(search.at);
        cv = color_sum(query_features, qf_begin, qf_end, features, f_begin, f_end, pose, lane,
                       kExact, kCustomColor, color);
        float penalty = kHasClashPenalty
            ? atom.settings.clash_weight * clash_sum(atoms, begin, lanes, pose, atom, kExact, kWeightedAtoms)
            : 0.0f;
        float shape_ov = climb_color
            ? overlap_sum(q_atoms, n_query, atoms, begin, lanes, pose, atom, kExact, kWeightedAtoms)
            : (search.overlap + penalty);
        if (climb_color) candidate_ov = shape_ov;
        metric = combined_score(shape_ov, sum_self, cv, sum_color, params.opt_param)
                 - penalty / sum_self;
      }
      bool better = !has_best || (metric > best_metric) ||
                    (best_metric == 0.0f && metric == 0.0f && candidate_ov > best.overlap);
      if (better) {
        has_best = true;
        best_metric = metric;
        best = search;
        best.overlap = candidate_ov;
        best_start = start_base + s;
        best_color = cv;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  return {best.at.q, float4(best.at.t, best.overlap), best_metric, best_color, best_start, count};
}

inline void write_overlay_output(
    const PartialBest winner,
    device const float4 *q_atoms, uint n_query,
    device const float4 *query_features, uint qf_begin, uint qf_end,
    const ConformerMeta qm,
    device const float4 *atoms, uint begin,
    device const float4 *features, uint f_begin, uint f_end,
    const ConformerMeta dm,
    const Lanes lanes, const AtomParameters atom, const ColorParameters color,
    device const Pose *start_poses, constant OverlayParams &params,
    ulong out_idx, uint lane,
    device float *out_shape, device float *out_color, device float *out_overlap,
    device Pose *out_pose, device uint *out_evaluations, device uint *out_steps,
    device float *out_color_overlap, device float *out_clash, device uint *out_start) {
  float sum_self = qm.self_overlap + dm.self_overlap;
  bool shared_color = (qm.feature_mask & dm.interacting_types_and_degenerate) != 0u;
  bool use_color = kJointColor && (params.opt_param < 1.0f) && shared_color;
  float sum_color = qm.self_color + dm.self_color;
  bool provided = kCustomStarts && (params.start_count != 0);
  bool current = kCustomStarts && (params.start_mode == 1);

  Rigid best_at = {winner.q, winner.t_ov.xyz};
  Pose best_p = pose_of(best_at);
  float best_color = winner.color;
  if (!use_color && shared_color) {
    best_color = color_sum(query_features, qf_begin, qf_end, features, f_begin, f_end, best_p, lane,
                           kExact, kCustomColor, color);
  }
  float final_overlap = (kHasClashPenalty || (kColorGradient && use_color))
      ? overlap_sum(q_atoms, n_query, atoms, begin, lanes, best_p, atom, kExact, kWeightedAtoms)
      : winner.t_ov.w;
  float final_clash = kHasExclusions
      ? clash_sum(atoms, begin, lanes, best_p, atom, kExact, kWeightedAtoms)
      : 0.0f;
  if (lane == 0) {
    out_shape[out_idx] = clamped_tanimoto(final_overlap, sum_self);
    out_color[out_idx] = clamped_tanimoto(best_color, sum_color);
    out_overlap[out_idx] = final_overlap;
    if (kHasExclusions) out_clash[out_idx] = final_clash;
    out_color_overlap[out_idx] = best_color;
    if (params.write_transform != 0u) {
      if (provided) {
        Pose input = start_poses[out_idx * params.start_stride + winner.start];
        Rigid start = rigid_of(relative_start(qm.frame, dm.frame, input));
        out_pose[out_idx] = refinement_pose(best_at, start);
        out_start[out_idx] = winner.start;
      } else if (current) {
        out_pose[out_idx] = refinement_pose(best_at, rigid_of(relative_pose(qm.frame, dm.frame)));
      } else {
        out_pose[out_idx] = best_p;
      }
    }
    if (params.write_stats != 0u) {
      out_evaluations[out_idx] = winner.evaluations;
      out_steps[out_idx] = lanes.steps;
    }
  }
}

inline uint overlay_batch_count(constant OverlayParams &params, uint n_query, uint n_qfeat) {
  if (params.start_count != 0u) return 1u + (params.start_count - 1u) / 16u;
  if (params.start_mode == 2u) return 1u + n_query;
  if (params.start_mode == 3u || params.start_mode == 4u) return 1u + n_qfeat;
  return 1u;
}

[[max_total_threads_per_threadgroup(kSimdGroups * 32)]]
kernel void overlay(device const float4 *query_atoms [[buffer(0)]],
                    device const uint *query_offsets [[buffer(1)]],
                    device const float4 *query_features [[buffer(2)]],
                    device const uint *query_feature_offsets [[buffer(3)]],
                    device const ConformerMeta *query_meta [[buffer(4)]],
                    device const float4 *atoms [[buffer(5)]],
                    device const uint *offsets [[buffer(6)]],
                    device const float4 *features [[buffer(7)]],
                    device const uint *feature_offsets [[buffer(8)]],
                    device const ConformerMeta *db_meta [[buffer(9)]],
                    device float *out_shape [[buffer(10)]],
                    device float *out_color [[buffer(11)]],
                    device float *out_overlap [[buffer(12)]],
                    device Pose *out_pose [[buffer(13)]],
                    device uint *out_evaluations [[buffer(14)]],
                    device uint *out_steps [[buffer(15)]],
                    constant OverlayParams &params [[buffer(16)]],
                    device float *out_color_overlap [[buffer(17)]],
                    device const Pose *start_poses [[buffer(18)]],
                    device const float2 *query_feature_params [[buffer(19)]],
                    device const float2 *feature_params [[buffer(20)]],
                    device const float *color_model [[buffer(21)]],
                    device const float *query_atom_weights [[buffer(22)]],
                    device const float *atom_weights [[buffer(23)]],
                    device const Exclusion *exclusions [[buffer(24)]],
                    device float *out_clash [[buffer(25)]],
                    device uint *out_start [[buffer(26)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Kept kept[kSimdGroups][16];
  threadgroup float kept_score[kSimdGroups][16];
  uint k = gid.x / 32, q = gid.y;
  if (k >= params.n_db) return;
  ulong out_idx = ulong(params.out_q_offset + q) * ulong(params.out_stride) + ulong(params.out_db_offset + k);
  const ConformerMeta qm = query_meta[q];
  const ConformerMeta dm = db_meta[k];
  uint q_begin = query_offsets[q], n_query = query_offsets[q + 1] - q_begin;
  device const float4 *q_atoms = query_atoms + q_begin;
  uint begin = offsets[k];
  uint end = offsets[k + 1];
  Lanes lanes = lanes_of(end - begin, n_query, kHasClashPenalty ? params.atom.n_exclusions : 0u, lane);
  AtomParameters atom = {kWeightedAtoms && (params.atom.weight_flags & 1u) ? query_atom_weights + q_begin : nullptr,
                         kWeightedAtoms && (params.atom.weight_flags & 2u) ? atom_weights : nullptr,
                         exclusions, params.atom, kExact};
  uint qf_begin = query_feature_offsets[q], qf_end = query_feature_offsets[q + 1];
  ColorParameters color = kCustomColor
      ? color_parameters(params.color_flags, color_model, query_feature_params, feature_params)
      : ColorParameters{nullptr, nullptr, nullptr};
  uint f_begin = feature_offsets[k], f_end = feature_offsets[k + 1];
  uint n_batches = overlay_batch_count(params, n_query, qf_end - qf_begin);
  PartialBest winner = run_overlay_batches(
      q_atoms, n_query, query_features, qf_begin, qf_end, qm,
      atoms, begin, features, f_begin, f_end, dm,
      lanes, atom, color, start_poses, params, out_idx, 0u, n_batches,
      lane, group, kept, kept_score);
  write_overlay_output(
      winner, q_atoms, n_query, query_features, qf_begin, qf_end, qm,
      atoms, begin, features, f_begin, f_end, dm,
      lanes, atom, color, start_poses, params, out_idx, lane,
      out_shape, out_color, out_overlap, out_pose, out_evaluations, out_steps,
      out_color_overlap, out_clash, out_start);
}

[[max_total_threads_per_threadgroup(kSimdGroups * 32)]]
kernel void overlay_partial(device const float4 *query_atoms [[buffer(0)]],
                            device const uint *query_offsets [[buffer(1)]],
                            device const float4 *query_features [[buffer(2)]],
                            device const uint *query_feature_offsets [[buffer(3)]],
                            device const ConformerMeta *query_meta [[buffer(4)]],
                            device const float4 *atoms [[buffer(5)]],
                            device const uint *offsets [[buffer(6)]],
                            device const float4 *features [[buffer(7)]],
                            device const uint *feature_offsets [[buffer(8)]],
                            device const ConformerMeta *db_meta [[buffer(9)]],
                            constant OverlayParams &params [[buffer(16)]],
                            device const Pose *start_poses [[buffer(18)]],
                            device const float2 *query_feature_params [[buffer(19)]],
                            device const float2 *feature_params [[buffer(20)]],
                            device const float *color_model [[buffer(21)]],
                            device const float *query_atom_weights [[buffer(22)]],
                            device const float *atom_weights [[buffer(23)]],
                            device const Exclusion *exclusions [[buffer(24)]],
                            device PartialBest *out_partials [[buffer(27)]],
                            uint3 gid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Kept kept[kSimdGroups][16];
  threadgroup float kept_score[kSimdGroups][16];
  uint k = gid.x / 32, q = gid.y;
  if (k >= params.n_db) return;
  uint slice = params.batch_base + gid.z;
  ulong out_idx = ulong(params.out_q_offset + q) * ulong(params.out_stride) + ulong(params.out_db_offset + k);
  const ConformerMeta qm = query_meta[q];
  const ConformerMeta dm = db_meta[k];
  uint q_begin = query_offsets[q], n_query = query_offsets[q + 1] - q_begin;
  device const float4 *q_atoms = query_atoms + q_begin;
  uint begin = offsets[k];
  uint end = offsets[k + 1];
  Lanes lanes = lanes_of(end - begin, n_query, kHasClashPenalty ? params.atom.n_exclusions : 0u, lane);
  AtomParameters atom = {kWeightedAtoms && (params.atom.weight_flags & 1u) ? query_atom_weights + q_begin : nullptr,
                         kWeightedAtoms && (params.atom.weight_flags & 2u) ? atom_weights : nullptr,
                         exclusions, params.atom, kExact};
  uint qf_begin = query_feature_offsets[q], qf_end = query_feature_offsets[q + 1];
  ColorParameters color = kCustomColor
      ? color_parameters(params.color_flags, color_model, query_feature_params, feature_params)
      : ColorParameters{nullptr, nullptr, nullptr};
  uint f_begin = feature_offsets[k], f_end = feature_offsets[k + 1];
  uint n_batches = overlay_batch_count(params, n_query, qf_end - qf_begin);
  uint b_begin = slice * params.batch_stride;
  uint b_end = min(b_begin + params.batch_stride, n_batches);
  PartialBest part = run_overlay_batches(
      q_atoms, n_query, query_features, qf_begin, qf_end, qm,
      atoms, begin, features, f_begin, f_end, dm,
      lanes, atom, color, start_poses, params, out_idx, b_begin, b_end,
      lane, group, kept, kept_score);
  if (lane == 0) {
    ulong part_idx = (ulong(q) * ulong(params.n_db) + ulong(k)) * ulong(params.n_slices) + ulong(slice);
    out_partials[part_idx] = part;
  }
}

kernel void overlay_reduce(device const float4 *query_atoms [[buffer(0)]],
                           device const uint *query_offsets [[buffer(1)]],
                           device const float4 *query_features [[buffer(2)]],
                           device const uint *query_feature_offsets [[buffer(3)]],
                           device const ConformerMeta *query_meta [[buffer(4)]],
                           device const float4 *atoms [[buffer(5)]],
                           device const uint *offsets [[buffer(6)]],
                           device const float4 *features [[buffer(7)]],
                           device const uint *feature_offsets [[buffer(8)]],
                           device const ConformerMeta *db_meta [[buffer(9)]],
                           device float *out_shape [[buffer(10)]],
                           device float *out_color [[buffer(11)]],
                           device float *out_overlap [[buffer(12)]],
                           device Pose *out_pose [[buffer(13)]],
                           device uint *out_evaluations [[buffer(14)]],
                           device uint *out_steps [[buffer(15)]],
                           constant OverlayParams &params [[buffer(16)]],
                           device float *out_color_overlap [[buffer(17)]],
                           device const Pose *start_poses [[buffer(18)]],
                           device const float2 *query_feature_params [[buffer(19)]],
                           device const float2 *feature_params [[buffer(20)]],
                           device const float *color_model [[buffer(21)]],
                           device const float *query_atom_weights [[buffer(22)]],
                           device const float *atom_weights [[buffer(23)]],
                           device const Exclusion *exclusions [[buffer(24)]],
                           device float *out_clash [[buffer(25)]],
                           device uint *out_start [[buffer(26)]],
                           device const PartialBest *partials [[buffer(27)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid.x / 32, q = gid.y;
  if (k >= params.n_db) return;
  ulong out_idx = ulong(params.out_q_offset + q) * ulong(params.out_stride) + ulong(params.out_db_offset + k);
  ulong part_base = (ulong(q) * ulong(params.n_db) + ulong(k)) * ulong(params.n_slices);
  PartialBest winner = {float4(1, 0, 0, 0), float4(0, 0, 0, -1.0f), -INFINITY, 0.0f, 0u, 0u};
  bool has_best = false;
  uint total_evals = 0u;
  for (uint s = 0; s < params.n_slices; ++s) {
    PartialBest part = partials[part_base + s];
    total_evals += part.evaluations;
    if (part.evaluations == 0u) continue;
    bool better = !has_best || (part.metric > winner.metric) ||
                  (winner.metric == 0.0f && part.metric == 0.0f && part.t_ov.w > winner.t_ov.w);
    if (better) {
      has_best = true;
      winner = part;
    }
  }
  winner.evaluations = total_evals;

  const ConformerMeta qm = query_meta[q];
  const ConformerMeta dm = db_meta[k];
  uint q_begin = query_offsets[q], n_query = query_offsets[q + 1] - q_begin;
  device const float4 *q_atoms = query_atoms + q_begin;
  uint begin = offsets[k];
  uint end = offsets[k + 1];
  Lanes lanes = lanes_of(end - begin, n_query, kHasClashPenalty ? params.atom.n_exclusions : 0u, lane);
  AtomParameters atom = {kWeightedAtoms && (params.atom.weight_flags & 1u) ? query_atom_weights + q_begin : nullptr,
                         kWeightedAtoms && (params.atom.weight_flags & 2u) ? atom_weights : nullptr,
                         exclusions, params.atom, kExact};
  uint qf_begin = query_feature_offsets[q], qf_end = query_feature_offsets[q + 1];
  ColorParameters color = kCustomColor
      ? color_parameters(params.color_flags, color_model, query_feature_params, feature_params)
      : ColorParameters{nullptr, nullptr, nullptr};
  uint f_begin = feature_offsets[k], f_end = feature_offsets[k + 1];
  write_overlay_output(
      winner, q_atoms, n_query, query_features, qf_begin, qf_end, qm,
      atoms, begin, features, f_begin, f_end, dm,
      lanes, atom, color, start_poses, params, out_idx, lane,
      out_shape, out_color, out_overlap, out_pose, out_evaluations, out_steps,
      out_color_overlap, out_clash, out_start);
}
