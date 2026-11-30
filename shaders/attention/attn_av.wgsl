// Unfused attention, step 4: weighted sum of values with the softmaxed scores.
//   Out[m, h*hd + d] = sum_{j < total} Prob[h, m, j] * V[h, j, d]
// Grid: (ceil(hd/64), rows, H).
struct Params { D: u32, H: u32, hd: u32, ctx: u32, scale: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> Prob: array<f32>;
@group(0) @binding(3) var<storage, read> Vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let d = g.x;
  let m = g.y;
  let h = g.z;
  if (d >= P.hd || m >= S.rows) { return; }
  let pb = (h * P.ctx + m) * P.ctx;
  let vb = h * P.ctx * P.hd;
  var acc = 0.0;
  for (var j = 0u; j < S.total; j = j + 1u) { acc = fma(Prob[pb + j], Vc[vb + j * P.hd + d], acc); }
  Out[m * P.D + h * P.hd + d] = acc;
}
