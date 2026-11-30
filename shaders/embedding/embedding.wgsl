// Token + learned positional embedding:
//   X[m, d] = wte[tokens[m], d] + wpe[pos0 + m, d]
// wte is read through load_w() so it can be f32, packed f16 or int8 (scale per vocab row).
struct Params { D: u32, V: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read> wpe: array<f32>;
@group(0) @binding(4) var<storage, read_write> X: array<f32>;
//#include weights

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let d = g.x;
  let m = g.y;
  if (m >= S.rows || d >= P.D) { return; }
  let tok = min(tokens[m], P.V - 1u); // ids are validated on the host; clamp defensively
  X[m * P.D + d] = load_w(tok * P.D + d, tok) + wpe[(S.pos0 + m) * P.D + d];
}
