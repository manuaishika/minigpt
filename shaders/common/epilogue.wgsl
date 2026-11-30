// Fused matmul epilogue. HAS_BIAS / ACT_GELU / ADD_RESIDUAL are compile-time
// constants, so unused branches are eliminated by the shader compiler.
// Order: acc + bias -> gelu -> + residual  (matches the transformer block).
fn epilogue(m: u32, n: u32, acc: f32) -> f32 {
  var v = acc;
  if (HAS_BIAS) { v = v + bias[n]; }
  if (ACT_GELU) { v = gelu(v); }
  if (ADD_RESIDUAL) { v = v + R[m * P.N + n]; }
  return v;
}
