// Tiled, register-blocked matmul (used for prefill, M > 1).
//
// Each workgroup of WG_X x WG_Y invocations computes a BM x BN output tile
// (BM = WG_Y*TM, BN = WG_X*TN). The K dimension is walked in BK-wide slabs:
// the A slab [BM x BK] and W slab [BK x BN] are staged in workgroup memory
// so every loaded element is reused TM (resp. TN) times from registers.
//
// Invocation (lx, ly) owns outputs at rows  row0 + ly + i*WG_Y  (i < TM)
//                                 and cols  col0 + lx + j*WG_X  (j < TN).
// The strided ownership keeps neighbouring invocations on neighbouring
// addresses both for workgroup-memory reads and for the final global store.
//
// Shared memory layout (k-major so the inner loop reads contiguous rows):
//   As[kk * BM + r]   Bs[kk * BN + c]
// Out-of-range rows/cols/k are zero-filled, so any M, N, K is supported.
struct Params { K: u32, N: u32, rows_override: u32, _p: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> C: array<f32>;
//#include weights
//#include epilogue

const BM: u32 = WG_Y * TM;
const BN: u32 = WG_X * TN;
const NT: u32 = WG_X * WG_Y;
var<workgroup> As: array<f32, BK * BM>;
var<workgroup> Bs: array<f32, BK * BN>;

fn rows() -> u32 { return select(S.rows, P.rows_override, P.rows_override > 0u); }

@compute @workgroup_size(WG_X, WG_Y)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) l: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let M = rows();
  let row0 = wg.y * BM;
  let col0 = wg.x * BN;
  var acc: array<f32, TM * TN>;
  for (var i = 0u; i < TM * TN; i = i + 1u) { acc[i] = 0.0; }

  for (var k0 = 0u; k0 < P.K; k0 = k0 + BK) {
    // Stage A: consecutive invocations read consecutive k of one row (coalesced).
    for (var i = li; i < BM * BK; i = i + NT) {
      let r = i / BK;
      let kk = i % BK;
      let gm = row0 + r;
      let gk = k0 + kk;
      var v = 0.0;
      if (gm < M && gk < P.K) { v = A[gm * P.K + gk]; }
      As[kk * BM + r] = v;
    }
    // Stage W: walk along W's contiguous dimension.
    for (var i = li; i < BK * BN; i = i + NT) {
      var c: u32;
      var kk: u32;
      if (TRANSPOSE_B) { c = i / BK; kk = i % BK; } else { kk = i / BN; c = i % BN; }
      let gn = col0 + c;
      let gk = k0 + kk;
      var v = 0.0;
      if (gn < P.N && gk < P.K) {
        if (TRANSPOSE_B) { v = load_w(gn * P.K + gk, gn); } else { v = load_w(gk * P.N + gn, gn); }
      }
      Bs[kk * BN + c] = v;
    }
    workgroupBarrier();

    for (var kk = 0u; kk < BK; kk = kk + 1u) {
      var a: array<f32, TM>;
      var b: array<f32, TN>;
      for (var i = 0u; i < TM; i = i + 1u) { a[i] = As[kk * BM + l.y + i * WG_Y]; }
      for (var j = 0u; j < TN; j = j + 1u) { b[j] = Bs[kk * BN + l.x + j * WG_X]; }
      for (var i = 0u; i < TM; i = i + 1u) {
        for (var j = 0u; j < TN; j = j + 1u) {
          acc[i * TN + j] = fma(a[i], b[j], acc[i * TN + j]);
        }
      }
    }
    workgroupBarrier();
  }

  for (var i = 0u; i < TM; i = i + 1u) {
    let gm = row0 + l.y + i * WG_Y;
    if (gm >= M) { continue; }
    for (var j = 0u; j < TN; j = j + 1u) {
      let gn = col0 + l.x + j * WG_X;
      if (gn < P.N) { C[gm * P.N + gn] = epilogue(gm, gn, acc[i * TN + j]); }
    }
  }
}
