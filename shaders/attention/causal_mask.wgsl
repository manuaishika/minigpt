// Unfused attention, step 2: causal mask. Query m (absolute position pos0+m)
// may only see keys j <= pos0 + m; later keys are set to -inf (NEG_INF) in place.
struct Params { D: u32, H: u32, hd: u32, ctx: u32, scale: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read_write> Scores: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let j = g.x;
  let m = g.y;
  let h = g.z;
  if (j >= S.total || m >= S.rows) { return; }
  if (j > S.pos0 + m) { Scores[(h * P.ctx + m) * P.ctx + j] = NEG_INF; }
}
