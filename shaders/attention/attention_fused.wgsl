// Fused causal attention for one (head, query) pair per workgroup.
//
//   q      = QKV[m, h*hd : (h+1)*hd] * (1/sqrt(hd))     (pre-scaled once)
//   s_j    = q . K[h, j]            for j <= pos0 + m   (causal: later keys skipped)
//   p_j    = exp(s_j - max s) / sum
//   out[m, h*hd + d] = sum_j p_j V[h, j, d]
//
// Scores for all visible keys live in workgroup memory (MAX_CTX floats), so
// the score matrix never touches global memory. K is read as vec4 (hd % 4 == 0
// is required and checked on the host). Grid: (H, rows).
struct Params { D: u32, H: u32, hd: u32, ctx: u32, scale: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> QKV: array<f32>;
@group(0) @binding(3) var<storage, read> Kc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> Vc: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

var<workgroup> qs: array<vec4<f32>, 32>;      // head_dim <= 128
var<workgroup> sc: array<f32, MAX_CTX>;
var<workgroup> red: array<f32, WG>;

fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s / 2u) {
    if (lid < s) {
      if (is_max) { red[lid] = max(red[lid], red[lid + s]); } else { red[lid] = red[lid] + red[lid + s]; }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let h = wg.x;
  let m = wg.y;
  if (m >= S.rows) { return; }
  let hd4 = P.hd / 4u;
  let qb = m * 3u * P.D + h * P.hd;
  for (var i = lid; i < hd4; i = i + WG) {
    let o = qb + 4u * i;
    qs[i] = vec4<f32>(QKV[o], QKV[o + 1u], QKV[o + 2u], QKV[o + 3u]) * P.scale;
  }
  workgroupBarrier();

  let n_keys = S.pos0 + m + 1u;
  let kb4 = h * P.ctx * hd4;
  var mx = NEG_INF;
  for (var j = lid; j < n_keys; j = j + WG) {
    var s = 0.0;
    let o = kb4 + j * hd4;
    for (var i = 0u; i < hd4; i = i + 1u) { s = s + dot(qs[i], Kc[o + i]); }
    sc[j] = s;
    mx = max(mx, s);
  }
  mx = reduce(mx, lid, true);

  var sum = 0.0;
  for (var j = lid; j < n_keys; j = j + WG) {
    let e = exp(sc[j] - mx);
    sc[j] = e;
    sum = sum + e;
  }
  sum = reduce(sum, lid, false); // its barriers also publish sc[] to the workgroup
  let inv = 1.0 / sum;

  let vb = h * P.ctx * P.hd;
  for (var d = lid; d < P.hd; d = d + WG) {
    var acc = 0.0;
    for (var j = 0u; j < n_keys; j = j + 1u) { acc = fma(sc[j], Vc[vb + j * P.hd + d], acc); }
    Out[m * P.D + h * P.hd + d] = acc * inv;
  }
}
