// Portable workgroup sum-reduction (shared-memory tree). WG must be a power of two.
var<workgroup> red_buf: array<f32, WG>;

fn reduce_sum(v: f32, lid: u32) -> f32 {
  red_buf[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s / 2u) {
    if (lid < s) { red_buf[lid] = red_buf[lid] + red_buf[lid + s]; }
    workgroupBarrier();
  }
  let r = red_buf[0];
  workgroupBarrier();
  return r;
}
