// Matrix-vector product with a transposed weight W[N,K] (tied LM head: wte[V,D]).
// Workgroup = WG_X lanes along K x WG_Y outputs. Each output's dot product is
// a contiguous row of W, so lanes read consecutive addresses; the WG_X lane
// partials are tree-reduced in workgroup memory.
struct Params { K: u32, N: u32, rows_override: u32, _p: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> C: array<f32>;
//#include weights
//#include epilogue

var<workgroup> part: array<f32, WG_X * WG_Y>;

fn rows() -> u32 { return select(S.rows, P.rows_override, P.rows_override > 0u); }

@compute @workgroup_size(WG_X, WG_Y)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let m = wg.y;
  if (m >= rows()) { return; }
  let n = wg.x * WG_Y + l.y;
  var acc = 0.0;
  if (n < P.N) {
    let a0 = m * P.K;
    let w0 = n * P.K;
    for (var k = l.x; k < P.K; k = k + WG_X) {
      acc = fma(A[a0 + k], load_w(w0 + k, n), acc);
    }
  }
  part[l.y * WG_X + l.x] = acc;
  workgroupBarrier();
  for (var s = WG_X / 2u; s > 0u; s = s / 2u) {
    if (l.x < s) { part[l.y * WG_X + l.x] = part[l.y * WG_X + l.x] + part[l.y * WG_X + l.x + s]; }
    workgroupBarrier();
  }
  if (l.x == 0u && n < P.N) { C[m * P.N + n] = epilogue(m, n, part[l.y * WG_X]); }
}
