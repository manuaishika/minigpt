// Greedy token selection: index of the maximum logit (ties -> lowest index).
// Single workgroup; each invocation scans a strided slice, then a shared-memory
// tree reduction over (value, index). Out[0] = index, Out[1] = bitcast(value).
struct Params { V: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var<storage, read> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<u32>;

var<workgroup> rv: array<f32, WG>;
var<workgroup> ri: array<u32, WG>;

fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool { return vb > va || (vb == va && ib < ia); }

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  var bv = NEG_INF;
  var bi = 0xffffffffu;
  for (var i = lid; i < P.V; i = i + WG) {
    let v = logits[i];
    if (better(bv, bi, v, i)) { bv = v; bi = i; }
  }
  rv[lid] = bv;
  ri[lid] = bi;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s / 2u) {
    if (lid < s && better(rv[lid], ri[lid], rv[lid + s], ri[lid + s])) {
      rv[lid] = rv[lid + s];
      ri[lid] = ri[lid + s];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    Out[0] = ri[0];
    Out[1] = bitcast<u32>(rv[0]);
  }
}
