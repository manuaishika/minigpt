// Top-k candidate selection (k <= 64) in a single workgroup.
// The logits are copied to a scratch buffer, then k rounds of
// "argmax + knock out" are performed. Cost O(k * V / WG) per invocation, which
// is cheap for the k used in sampling and avoids transferring all V logits to
// the CPU. Out[2r] = index, Out[2r+1] = bitcast(value), in descending order
// (ties -> lowest index first, matching the CPU implementation).
struct Params { V: u32, K: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var<storage, read> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<u32>;

var<workgroup> rv: array<f32, WG>;
var<workgroup> ri: array<u32, WG>;

const TAKEN: f32 = -3.4e38;

fn better(va: f32, ia: u32, vb: f32, ib: u32) -> bool { return vb > va || (vb == va && ib < ia); }

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  for (var i = lid; i < P.V; i = i + WG) { scratch[i] = logits[i]; }
  storageBarrier();
  workgroupBarrier();
  for (var r = 0u; r < P.K; r = r + 1u) {
    var bv = TAKEN;
    var bi = 0xffffffffu;
    for (var i = lid; i < P.V; i = i + WG) {
      let v = scratch[i];
      if (v > TAKEN && better(bv, bi, v, i)) { bv = v; bi = i; }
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
      Out[2u * r] = ri[0];
      Out[2u * r + 1u] = bitcast<u32>(rv[0]);
      if (ri[0] < P.V) { scratch[ri[0]] = TAKEN; }
    }
    storageBarrier();
    workgroupBarrier();
  }
}
