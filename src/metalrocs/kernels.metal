#include <metal_stdlib>
using namespace metal;

constant float kP2 = 2.7f * 2.7f;
constant float kCutoff2 = 4.5f * 4.5f;
// Every color feature has radius 1.08265, so alpha = kappa / 1.08265**2.
constant float kColorAlpha = 1.99997153936f;

// pubchem-align3d evaluates exp(x) as (1 + x/1024)^1024. That equals
// exp(1024 * log1p(x/1024)); the series below keeps float32 accurate for x > -12.
inline float pubchem_exp(float x) {
  return exp(x * (1.0f + x * (-1.0f / 2048.0f + x * (1.0f / 3145728.0f - x / 4294967296.0f))));
}

inline float pair_value(float d2, float s, float inv_s, float gamma) {
  float v = (kP2 * M_PI_F * sqrt(M_PI_F)) * inv_s * rsqrt(s) * pubchem_exp(-gamma * d2);
  return d2 < kCutoff2 ? v : 0.0f;
}

inline float pair_overlap(float4 a, float4 b) {
  float3 d = a.xyz - b.xyz;
  float s = a.w + b.w;
  float inv_s = 1.0f / s;
  return pair_value(dot(d, d), s, inv_s, a.w * b.w * inv_s);
}

// Color features carry their type in w and overlap only features of the same type.
inline float color_overlap(float4 a, float4 b) {
  return a.w == b.w ? pair_overlap(float4(a.xyz, kColorAlpha), float4(b.xyz, kColorAlpha)) : 0.0f;
}

struct Pose {
  float4 row[3];
};

struct ConformerMeta {
  float self_overlap;
  float self_color;
  uint feature_mask;
  uint degenerate;
  Pose frame;
};

struct OverlayParams {
  uint n_db;
  float opt_param;
  uint write_transform;
  uint write_stats;
};

inline float3 apply(const Pose pose, float3 v) {
  return float3(dot(pose.row[0].xyz, v) + pose.row[0].w,
                dot(pose.row[1].xyz, v) + pose.row[1].w,
                dot(pose.row[2].xyz, v) + pose.row[2].w);
}

inline Pose after(Pose a, Pose b) {
  Pose p;
  for (int i = 0; i < 3; ++i)
    p.row[i] = a.row[i].x * b.row[0] + a.row[i].y * b.row[1] + a.row[i].z * b.row[2] +
               float4(0, 0, 0, a.row[i].w);
  return p;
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

inline float clamped_tanimoto(float overlap, float self_sum) {
  float u = self_sum - overlap;
  return u > 0.0f ? clamp(overlap / u, 0.0f, 1.0f) : 0.0f;
}

inline float color_sum(device const float4 *q_features, uint n_q_features,
                       device const float4 *features, uint f_begin, uint f_end,
                       const Pose pose, uint lane) {
  float sum = 0.0f;
  for (uint i = f_begin + lane; i < f_end; i += 32) {
    float4 moved = float4(apply(pose, features[i].xyz), features[i].w);
    for (uint j = 0; j < n_q_features; ++j) sum += color_overlap(moved, q_features[j]);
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

inline Lanes lanes_of(uint n, uint n_query, uint lane) {
  uint groups = 1, steps = 0, best = UINT_MAX;
  for (uint g = 1; g <= min(n_query, 32u); ++g) {
    uint rounds = (n * g + 31) / 32, chunk = (n_query + g - 1) / g;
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

inline float overlap_sum(device const float4 *query, uint n_query,
                         device const float4 *atoms, uint begin, const Lanes lanes,
                         const Pose pose) {
  float sum = 0.0f;
  for (uint i = lanes.atom, g = lanes.chunk; g < lanes.groups; advance(lanes, i, g)) {
    float4 a = atoms[begin + i];
    float4 moved = float4(apply(pose, a.xyz), a.w);
    for (uint j = g; j < n_query; j += lanes.groups) sum += pair_overlap(moved, query[j]);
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

kernel void self_color(device const float4 *features [[buffer(0)]],
                       device const uint *offsets [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid / 32;
  uint begin = offsets[k], end = offsets[k + 1];
  float sum = 0.0f;
  for (uint i = begin + lane; i < end; i += 32) {
    float4 f = features[i];
    for (uint j = begin; j < end; ++j) sum += color_overlap(f, features[j]);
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
                       constant uint &n_db [[buffer(13)]],
                       device float *out_color_overlap [[buffer(14)]],
                       uint2 gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint k = gid.x / 32, q = gid.y;
  if (k >= n_db) return;
  ulong idx = ulong(q) * ulong(n_db) + ulong(k);
  const ConformerMeta qm = query_meta[q];
  const ConformerMeta dm = db_meta[k];
  Pose pose = relative_pose(qm.frame, dm.frame);

  uint q_begin = query_offsets[q], n_query = query_offsets[q + 1] - q_begin;
  Lanes lanes = atom_per_lane(offsets[k + 1] - offsets[k], n_query, lane);
  float ov = overlap_sum(query_atoms + q_begin, n_query, atoms, offsets[k], lanes, pose);

  float cv = 0.0f;
  if ((qm.feature_mask & dm.feature_mask) != 0u) {
    uint qf_begin = query_feature_offsets[q], n_qf = query_feature_offsets[q + 1] - qf_begin;
    cv = color_sum(query_features + qf_begin, n_qf, features, feature_offsets[k],
                   feature_offsets[k + 1], pose, lane);
  }
  if (lane == 0) {
    out_shape[idx] = clamped_tanimoto(ov, qm.self_overlap + dm.self_overlap);
    out_color[idx] = clamped_tanimoto(cv, qm.self_color + dm.self_color);
    out_overlap[idx] = ov;
    out_color_overlap[idx] = cv;
  }
}

// The rest of this file ports the search of pubchem-align3d
// Neighbor_Conformers (shape_neighbor.cpp).

constant uint kPreIters = 10;
constant uint kPostIters = 30;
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

inline Rigid rigid_of(Pose m) {
  float m0 = m.row[0].x, m1 = m.row[0].y, m2 = m.row[0].z;
  float m3 = m.row[1].x, m4 = m.row[1].y, m5 = m.row[1].z;
  float m6 = m.row[2].x, m7 = m.row[2].y, m8 = m.row[2].z;
  float trace = 1 + m0 + m4 + m8;
  float4 q;
  if (trace > 0.00001f) {
    float s = 2 * sqrt(trace);
    q = float4(0.25f * s, (m7 - m5) / s, (m2 - m6) / s, (m3 - m1) / s);
  } else if (m0 > m4 && m0 > m8) {
    float s = 2 * sqrt(1 + m0 - m4 - m8);
    q = float4((m7 - m5) / s, 0.25f * s, (m3 + m1) / s, (m2 + m6) / s);
  } else if (m4 > m8) {
    float s = 2 * sqrt(1 + m4 - m0 - m8);
    q = float4((m2 - m6) / s, (m3 + m1) / s, 0.25f * s, (m7 + m5) / s);
  } else {
    float s = 2 * sqrt(1 + m8 - m0 - m4);
    q = float4((m3 - m1) / s, (m2 + m6) / s, (m7 + m5) / s, 0.25f * s);
  }
  return {normalize(q), float3(m.row[0].w, m.row[1].w, m.row[2].w)};
}

inline Overlap overlap_gradient(device const float4 *query, uint n_query,
                                device const float4 *atoms, uint begin, const Lanes lanes,
                                const Pose pose) {
  float value = 0.0f;
  float3 dq = 0.0f, dt = 0.0f;
  for (uint i = lanes.atom, g = lanes.chunk; g < lanes.groups; advance(lanes, i, g)) {
    float4 a = float4(apply(pose, atoms[begin + i].xyz), atoms[begin + i].w);
    float3 pull = 0.0f;
    for (uint j = g; j < n_query; j += lanes.groups) {
      float4 b = query[j];
      float3 d = a.xyz - b.xyz;
      float s = a.w + b.w;
      float inv_s = 1.0f / s;
      float gamma = a.w * b.w * inv_s;
      float v = pair_value(dot(d, d), s, inv_s, gamma);
      value += v;
      pull += d * (2.0f * gamma * v);
    }
    dq += 2.0f * cross(a.xyz, pull);
    dt += pull;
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
                                  device const float4 *q_feat, uint n_q_feat,
                                  device const float4 *features, uint f_begin, uint f_end,
                                  const Pose pose, float sum_color,
                                  float opt_param, uint lane) {
  float cv = color_sum(q_feat, n_q_feat, features, f_begin, f_end, pose, lane);
  return combined_score(shape_ov, sum_shape, cv, sum_color, opt_param);
}

inline Search start_search(device const float4 *query, uint n_query, device const float4 *atoms,
                           uint begin, const Lanes lanes, Rigid at, thread uint &evaluations) {
  ++evaluations;
  Overlap start = overlap_gradient(query, n_query, atoms, begin, lanes, pose_of(at));
  return {start.value, at, start.grad, -0.001f, -0.01f};
}

// Runs iterations first to last - 1 of the climb, from where search stopped.
inline Search climb(device const float4 *query, uint n_query, device const float4 *atoms,
                    uint begin, const Lanes lanes, Search search, uint first, uint last,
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
        overlap = 0.0f;
        converged = true;
        break;
      }
      Rigid step = {float4(sqrt(1.0f - dot(step_q, step_q)), step_q), step_t};
      Pose moved = after(pose_of(step), pose_of(at));
      Rigid trial = rigid_of(moved);
      Overlap o = overlap_gradient(query, n_query, atoms, begin, lanes, moved);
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
                    uint2 gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Kept kept[kSimdGroups][16];
  threadgroup float kept_score[kSimdGroups][16];
  uint k = gid.x / 32, q = gid.y;
  if (k >= params.n_db) return;
  ulong idx = ulong(q) * ulong(params.n_db) + ulong(k);
  const ConformerMeta qm = query_meta[q];
  const ConformerMeta dm = db_meta[k];
  uint q_begin = query_offsets[q], n_query = query_offsets[q + 1] - q_begin;
  device const float4 *q_atoms = query_atoms + q_begin;
  uint begin = offsets[k];
  Lanes lanes = lanes_of(offsets[k + 1] - begin, n_query, lane);
  bool wide = (qm.degenerate != 0u) || (dm.degenerate != 0u);
  float sum_self = qm.self_overlap + dm.self_overlap;
  bool shared_color = (qm.feature_mask & dm.feature_mask) != 0u;
  bool use_color = (params.opt_param < 1.0f) && shared_color;
  uint qf_begin = query_feature_offsets[q], n_q_feat = query_feature_offsets[q + 1] - qf_begin;
  device const float4 *q_feat = query_features + qf_begin;
  uint f_begin = feature_offsets[k], f_end = feature_offsets[k + 1];
  float sum_color = qm.self_color + dm.self_color;
  uint n_starts = wide ? 16 : 4;
  uint count = 0;

  // Cycle 0 runs on every start and keeps where each one stopped.
  float prelim = 0.0f;
  for (uint s = 0; s < n_starts; ++s) {
    Rigid start = {kStarts[s], float3(0)};
    if (!wide) {
      float top = -1.0f;
      for (uint m = 0; m < 7; ++m) {
        Rigid nudged = {kNudged[s][m], float3(0)};
        Pose p = pose_of(nudged);
        float v = overlap_sum(q_atoms, n_query, atoms, begin, lanes, p);
        ++count;
        float metric = use_color
            ? color_combined_score(v, sum_self, q_feat, n_q_feat, features, f_begin, f_end,
                                   p, sum_color, params.opt_param, lane)
            : v;
        if (metric > top) {
          top = metric;
          start = nudged;
        }
      }
    }
    Search search = start_search(q_atoms, n_query, atoms, begin, lanes, start, count);
    search = climb(q_atoms, n_query, atoms, begin, lanes, search, 0, kPreIters, count);
    float score0 = use_color
        ? color_combined_score(search.overlap, sum_self, q_feat, n_q_feat, features,
                               f_begin, f_end, pose_of(search.at), sum_color,
                               params.opt_param, lane)
        : clamped_tanimoto(search.overlap, sum_self);
    if (lane == 0) {
      kept[group][s] = pack(search);
      kept_score[group][s] = score0;
    }
    prelim = max(prelim, score0);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // When no start scores above 0 after cycle 0, pubchem-align3d drops every start and returns
  // a pose it never computed, so every start continues here instead.
  Search best = {-1.0f, {float4(1, 0, 0, 0), float3(0)}};
  float best_metric = -1.0f;
  float best_color = 0.0f;
  for (uint s = 0; s < n_starts; ++s) {
    if (prelim > 0.0f && kept_score[group][s] <= kCycle1ScoreRatio * prelim) continue;
    Search search = unpack(kept[group][s]);
    search = climb(q_atoms, n_query, atoms, begin, lanes, search, kPreIters, kPreIters + kPostIters, count);
    float cv = 0.0f;
    float metric = search.overlap;
    if (use_color) {
      cv = color_sum(q_feat, n_q_feat, features, f_begin, f_end, pose_of(search.at), lane);
      metric = combined_score(search.overlap, sum_self, cv, sum_color, params.opt_param);
    }
    bool better = metric > best_metric;
    if (!better && best_metric == 0.0f && metric == 0.0f && search.overlap > best.overlap) {
      better = true;
    }
    if (better) {
      best_metric = metric;
      best = search;
      best_color = cv;
    }
  }
  Pose best_p = pose_of(best.at);
  if (!use_color && shared_color) {
    best_color = color_sum(q_feat, n_q_feat, features, f_begin, f_end, best_p, lane);
  }
  if (lane == 0) {
    out_shape[idx] = clamped_tanimoto(best.overlap, sum_self);
    out_color[idx] = clamped_tanimoto(best_color, sum_color);
    out_overlap[idx] = best.overlap;
    out_color_overlap[idx] = best_color;
    if (params.write_transform != 0u) {
      out_pose[idx] = best_p;
    }
    if (params.write_stats != 0u) {
      out_evaluations[idx] = count;
      out_steps[idx] = lanes.steps;
    }
  }
}
