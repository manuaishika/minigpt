// Scatter the K and V parts of the fused QKV projection into the KV cache.
//   QKV  [rows, 3D]           columns: q | k | v, each D = H*hd wide
//   Kc,Vc [H, ctx, hd]         cache for one layer
// Row m is written at absolute position pos0 + m.
struct Params { D: u32, H: u32, hd: u32, ctx: u32, scale: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> QKV: array<f32>;
@group(0) @binding(3) var<storage, read_write> Kc: array<f32>;
@group(0) @binding(4) var<storage, read_write> Vc: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let c = g.x;
  let m = g.y;
  if (m >= S.rows || c >= P.D) { return; }
  let h = c / P.hd;
  let d = c % P.hd;
  let dst = (h * P.ctx + S.pos0 + m) * P.hd + d;
  let src = m * 3u * P.D;
  Kc[dst] = QKV[src + P.D + c];
  Vc[dst] = QKV[src + 2u * P.D + c];
}
