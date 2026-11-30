// Matrix-vector product for decode (one row of A per workgroup row, W is [K,N]).
//
// Workgroup = WG_X output columns x WG_Y K-slices ("split-K").
// Invocation (lx, ly) accumulates column n = wg.x*WG_X + lx over
// k = ly, ly+WG_Y, ...; adjacent lx read adjacent W addresses (coalesced),
// all invocations of a ly read the same A element (broadcast).
// The WG_Y partial sums are then tree-reduced in workgroup memory.
// Splitting K raises the number of in-flight invocations, which matters for
// small N (e.g. N=256) on GPUs with many execution units.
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
  let n = wg.x * WG_X + l.x;
  var acc = 0.0;
  if (n < P.N) {
    let a0 = m * P.K;
    for (var k = l.y; k < P.K; k = k + WG_Y) {
      acc = fma(A[a0 + k], load_w(k * P.N + n, n), acc);
    }
  }
  part[l.y * WG_X + l.x] = acc;
  workgroupBarrier();
  for (var s = WG_Y / 2u; s > 0u; s = s / 2u) {
    if (l.y < s) { part[l.y * WG_X + l.x] = part[l.y * WG_X + l.x] + part[(l.y + s) * WG_X + l.x]; }
    workgroupBarrier();
  }
  if (l.y == 0u && n < P.N) { C[m * P.N + n] = epilogue(m, n, part[l.x]); }
}
