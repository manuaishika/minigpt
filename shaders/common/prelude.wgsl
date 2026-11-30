// Shared prelude, prepended to every kernel by src/gpu/pipelines/shaderTemplate.ts.
// `Step` holds per-forward-pass values written once per step by the host:
//   rows  = number of new tokens processed in this pass (1 for decode)
//   pos0  = absolute position of the first new token (= tokens already in the KV cache)
//   total = pos0 + rows (number of keys visible to the last query)
struct Step { rows: u32, pos0: u32, total: u32, _pad: u32 }

const NEG_INF: f32 = -3.0e38;
const GELU_C: f32 = 0.7978845608028654; // sqrt(2/pi)

// tanh-approximated GELU (GPT-2 "gelu_new"). The tanh argument is clamped
// because some backends implement tanh via exp() and overflow for |x| > ~44.
fn gelu(x: f32) -> f32 {
  let inner = clamp(GELU_C * (x + 0.044715 * x * x * x), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(inner));
}
