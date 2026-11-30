// LayerNorm over the last dimension, one workgroup per row.
//   Y[r] = (X[r] - mean) / sqrt(var + eps) * gamma + beta     (biased variance)
// Two-pass (mean, then centred sum of squares) for numerical stability.
// With last_row_only=1 a single workgroup normalises row (rows-1) into Y[0]
// (final LayerNorm before the LM head: only the last position is needed).
// Reductions go through reduce_sum(), provided by either
// common/reduce_workgroup.wgsl (portable) or common/reduce_subgroup.wgsl.
struct Params { D: u32, eps: f32, last_row_only: u32, rows_override: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read> gamma: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
//#include reduce

fn rows() -> u32 { return select(S.rows, P.rows_override, P.rows_override > 0u); }

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32 /*#REDUCE_ARGS*/) {
  let n_out = select(rows(), 1u, P.last_row_only == 1u);
  if (wg.x >= n_out) { return; }
  let in_row = select(wg.x, rows() - 1u, P.last_row_only == 1u);
  let xo = in_row * P.D;
  let yo = wg.x * P.D;
  let inv_d = 1.0 / f32(P.D);

  var s = 0.0;
  for (var d = lid; d < P.D; d = d + WG) { s = s + X[xo + d]; }
  let mean = reduce_sum(s, lid /*#REDUCE_PASS*/) * inv_d;

  var q = 0.0;
  for (var d = lid; d < P.D; d = d + WG) {
    let c = X[xo + d] - mean;
    q = q + c * c;
  }
  let inv_std = inverseSqrt(reduce_sum(q, lid /*#REDUCE_PASS*/) * inv_d + P.eps);
  for (var d = lid; d < P.D; d = d + WG) {
    Y[yo + d] = (X[xo + d] - mean) * inv_std * gamma[d] + beta[d];
  }
}
