// Unfused attention, step 1: raw scaled scores for every (head, query, key<total).
//   Scores[h, m, j] = (q_m . k_j) / sqrt(hd)       layout [H, ctx, ctx]
// Grid: (ceil(total/64), rows, H). Masking is a separate kernel (causal_mask.wgsl).
struct Params { D: u32, H: u32, hd: u32, ctx: u32, scale: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> QKV: array<f32>;
@group(0) @binding(3) var<storage, read> Kc: array<f32>;
@group(0) @binding(4) var<storage, read_write> Scores: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let j = g.x;
  let m = g.y;
  let h = g.z;
  if (j >= S.total || m >= S.rows) { return; }
  let qb = m * 3u * P.D + h * P.hd;
  let kb = (h * P.ctx + j) * P.hd;
  var s = 0.0;
  for (var d = 0u; d < P.hd; d = d + 1u) { s = fma(QKV[qb + d], Kc[kb + d], s); }
  Scores[(h * P.ctx + m) * P.ctx + j] = s * P.scale;
}
