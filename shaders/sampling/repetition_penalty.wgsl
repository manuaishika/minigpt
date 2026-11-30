// CTRL-style repetition penalty applied in place to the logits of previously
// seen tokens (ids are de-duplicated on the host):
//   logit > 0 ? logit / penalty : logit * penalty
struct Params { count: u32, penalty: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= P.count) { return; }
  let id = ids[g.x];
  let v = logits[id];
  logits[id] = select(v * P.penalty, v / P.penalty, v > 0.0);
}
