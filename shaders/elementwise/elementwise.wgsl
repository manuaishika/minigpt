// Elementwise kernels over a [rows, cols] row-major tensor; OP selects:
//   0 add        C = A + B
//   1 mul        C = A * B
//   2 scale      C = A * scalar
//   3 bias_add   C = A + B[col]          (B is a [cols] vector)
//   4 gelu       C = gelu(A)
// rows = rows_override if non-zero else Step.rows. The grid is 2-D so element
// counts beyond 65535 workgroups are supported.
struct Params { cols: u32, rows_override: u32, scalar: f32, _p: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let rows = select(S.rows, P.rows_override, P.rows_override > 0u);
  let i = (wg.y * nwg.x + wg.x) * 256u + lid;
  if (i >= rows * P.cols) { return; }
  let a = A[i];
  var r: f32;
  if (OP == 0u) { r = a + B[i]; }
  else if (OP == 1u) { r = a * B[i]; }
  else if (OP == 2u) { r = a * P.scalar; }
  else if (OP == 3u) { r = a + B[i % P.cols]; }
  else { r = gelu(a); }
  C[i] = r;
}
