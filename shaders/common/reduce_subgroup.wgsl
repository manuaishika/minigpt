// Subgroup-accelerated workgroup sum-reduction (requires the `subgroups` feature).
// subgroupAdd reduces within each subgroup in registers; one elected lane per
// subgroup then deposits its partial into a slot claimed with an atomic
// counter. This does not assume any particular mapping of invocations to
// subgroups or any particular subgroup size.
var<workgroup> red_part: array<f32, WG>;
var<workgroup> red_count: atomic<u32>;
var<workgroup> red_total: f32;

fn reduce_sum(v: f32, lid: u32, sg_lane: u32) -> f32 {
  if (lid == 0u) { atomicStore(&red_count, 0u); }
  workgroupBarrier();
  let s = subgroupAdd(v);
  if (sg_lane == 0u) {
    let slot = atomicAdd(&red_count, 1u);
    red_part[slot] = s;
  }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&red_count);
    var t = 0.0;
    for (var i = 0u; i < n; i = i + 1u) { t = t + red_part[i]; }
    red_total = t;
  }
  workgroupBarrier();
  return red_total;
}
