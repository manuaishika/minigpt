// Baseline matmul: one invocation per output element, no data reuse.
//   C[M,N] = epilogue(A[M,K] @ W)
//   W is [K,N] row-major, or [N,K] when TRANSPOSE_B (e.g. tied LM head = wte[V,D]).
// M = rows_override if non-zero, else Step.rows.
struct Params { K: u32, N: u32, rows_override: u32, _p: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> C: array<f32>;
//#include weights
//#include epilogue

fn rows() -> u32 { return select(S.rows, P.rows_override, P.rows_override > 0u); }

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = g.x;
  let m = g.y;
  if (m >= rows() || n >= P.N) { return; }
  var acc = 0.0;
  for (var k = 0u; k < P.K; k = k + 1u) {
    var wi: u32;
    if (TRANSPOSE_B) { wi = n * P.K + k; } else { wi = k * P.N + n; }
    acc = acc + A[m * P.K + k] * load_w(wi, n);
  }
  C[m * P.N + n] = epilogue(m, n, acc);
}
