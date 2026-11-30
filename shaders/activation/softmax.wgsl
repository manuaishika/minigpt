// Numerically stable row softmax, one workgroup per row, in place.
//   cols   = Step.total if use_total == 1 (attention), else P.cols
//   row r of workgroup (x, y) starts at ((y * group_stride) + x) * stride
// For attention scores [H, ctx, ctx]: grid (rows, H), group_stride = stride = ctx.
// Entries equal to NEG_INF (masked) become exactly 0.
struct Params { cols: u32, stride: u32, use_total: u32, group_stride: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read_write> X: array<f32>;

var<workgroup> red: array<f32, WG>;

fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s / 2u) {
    if (lid < s) {
      if (is_max) { red[lid] = max(red[lid], red[lid + s]); } else { red[lid] = red[lid] + red[lid + s]; }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = select(P.cols, S.total, P.use_total == 1u);
  let base = (wg.y * P.group_stride + wg.x) * P.stride;
  var mx = NEG_INF;
  for (var c = lid; c < cols; c = c + WG) { mx = max(mx, X[base + c]); }
  mx = reduce(mx, lid, true);
  var sum = 0.0;
  for (var c = lid; c < cols; c = c + WG) {
    let e = exp(X[base + c] - mx);
    X[base + c] = e;
    sum = sum + e;
  }
  let inv = 1.0 / reduce(sum, lid, false);
  for (var c = lid; c < cols; c = c + WG) { X[base + c] = X[base + c] * inv; }
}
