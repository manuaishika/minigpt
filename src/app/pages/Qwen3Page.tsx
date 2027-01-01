/**
 * Qwen3-0.6B: a second, from-scratch engine in Python + NumPy (python/qwen3/).
 * This page shows its recorded validation against Hugging Face transformers
 * and its benchmark, loaded from public/benchmarks/qwen3-*.json. The engine
 * itself runs in Python; nothing here claims it runs in the browser.
 */
import { useEffect, useState } from 'react';
import { BarChart } from '../components/BarChart';
import { Stat } from '../components/Stat';

interface Validation {
  reference: string;
  maxAbsLogitDiff: number;
  passed: boolean;
  prompts: { text: string; tokens: number; maxAbsLogitDiff: number; argmaxAgreement: number; maxAbsRefLogit: number; kvCacheVsFullMaxDiff: number }[];
  greedy: { prompt: string; ours: string; reference: string; identical: boolean; tokensCompared: number };
}

interface Bench {
  parameters: number;
  promptTokens: number;
  newTokens: number;
  cpuCount: number;
  platform: string;
  numpy: string;
  weightBytes: number;
  loadSeconds: number;
  kvCache: { prefillMs: number; decodeMedianMsPerToken: number; decodeTokensPerSecond: number; steps: number };
  noCache: { decodeMedianMsPerToken: number; decodeTokensPerSecond: number };
  kvCacheSpeedup: number;
  sameTokens: boolean;
  kvCacheBytesAt4096: number;
  transformers?: { version: string; torch: string; threads: number; prefillMs: number; endToEndTokensPerSecond: number };
}

const DIFFS: [string, string, string][] = [
  ['Normalisation', 'LayerNorm (mean + variance, bias)', 'RMSNorm (scale only), float32 accumulation'],
  ['Positions', 'learned absolute embedding', 'rotary embedding (RoPE, θ = 10⁶), rotate-half layout'],
  ['Attention', '4 heads, each with its own K/V', 'grouped-query: 16 query heads share 8 K/V heads'],
  ['Q/K', 'used as projected', 'per-head RMSNorm on queries and keys before RoPE (QK-norm)'],
  ['Feed-forward', 'GELU(x W₁) W₂', 'SwiGLU: (SiLU(x W_gate) ⊙ x W_up) W_down'],
  ['Biases', 'on every linear layer', 'none'],
  ['Tokenizer', 'byte-level BPE, 8,192 tokens (trained here)', 'Qwen2 byte-level BPE, 151,643 tokens + 26 special'],
  ['Size', '5.3M parameters', '596M parameters (440M non-embedding), 28 layers'],
];

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 7.34e-5 -> "7.34×10⁻⁵" */
const esc = (n: number) => {
  const [m, e] = n.toExponential(2).split('e');
  return `${m}×10${String(Number(e)).split('').map((c) => SUP[c] ?? c).join('')}`;
};

export function Qwen3Page() {
  const [v, setV] = useState<Validation | null>(null);
  const [b, setB] = useState<Bench | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    Promise.all([fetch('./benchmarks/qwen3-validation.json').then((r) => r.json()), fetch('./benchmarks/qwen3-benchmark.json').then((r) => r.json())])
      .then(([a, c]) => {
        setV(a);
        setB(c);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const e2e = b ? (b.kvCache.steps + 1) / ((b.kvCache.prefillMs + b.kvCache.steps * b.kvCache.decodeMedianMsPerToken) / 1000) : 0;
  return (
    <div className="page">
      <section>
        <div className="eyebrow">Qwen3-0.6B · pure NumPy</div>
        <h1 className="display">A real 0.6B-parameter LLM, <i>from scratch</i> in NumPy.</h1>
        <p className="lede">
          A second engine in this repository (<code>python/qwen3/</code>) runs Alibaba's Qwen3-0.6B with no PyTorch at inference time: RMSNorm, rotary
          embeddings, grouped-query attention with QK-norm, SwiGLU, a KV cache and Qwen's byte-level BPE, written with NumPy. It is checked logit by
          logit against Hugging Face <code>transformers</code>. It runs in Python on the CPU; the browser engine on the other pages runs the
          GPT-2-style model on the GPU.
        </p>
      </section>

      {err && <div className="banner err">Could not load recorded results: {err}</div>}

      {v && b && (
        <div className="grid cols-4" data-testid="qwen3-stats">
          <Stat label="Max |logit diff| vs HF" value={esc(v.maxAbsLogitDiff)} hint={`over ${v.prompts.length} prompts; logits reach ±${Math.max(...v.prompts.map((p) => p.maxAbsRefLogit)).toFixed(0)}`} />
          <Stat label="Top-1 agreement" value={`${(100 * Math.min(...v.prompts.map((p) => p.argmaxAgreement))).toFixed(0)}%`} hint="every position, every prompt" />
          <Stat label="Decode, KV cache" value={b.kvCache.decodeTokensPerSecond.toFixed(1)} unit="tok/s" hint={`${b.kvCache.decodeMedianMsPerToken.toFixed(1)} ms/token median`} />
          <Stat label="KV-cache speed-up" value={`${b.kvCacheSpeedup.toFixed(2)}×`} hint={`vs recomputing the sequence; identical tokens: ${b.sameTokens ? 'yes' : 'no'}`} />
        </div>
      )}

      {v && (
        <div className="card" data-testid="qwen3-validation">
          <h2>
            Validation against Hugging Face <span className="sub">{v.reference}; same bf16 checkpoint upcast to float32 on both sides</span>
          </h2>
          <table className="data">
            <thead>
              <tr><th>Prompt</th><th className="num">Tokens</th><th className="num">max |Δ logit|</th><th className="num">max |logit|</th><th className="num">top-1 match</th><th className="num">KV cache vs recompute</th></tr>
            </thead>
            <tbody>
              {v.prompts.map((p) => (
                <tr key={p.text}>
                  <td className="mono small" style={{ whiteSpace: 'pre-wrap' }}>{p.text.length > 48 ? p.text.slice(0, 48) + '…' : p.text}</td>
                  <td className="num">{p.tokens}</td>
                  <td className="num">{p.maxAbsLogitDiff.toExponential(2)}</td>
                  <td className="num">{p.maxAbsRefLogit.toFixed(1)}</td>
                  <td className="num">{(p.argmaxAgreement * 100).toFixed(0)}%</td>
                  <td className="num">{p.kvCacheVsFullMaxDiff.toExponential(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <hr className="sep" />
          <div className="grid cols-2">
            <div>
              <div className="small faint" style={{ marginBottom: 6 }}>Greedy chat reply · this engine</div>
              <div style={{ fontFamily: 'var(--serif)', fontSize: 18 }}>“{v.greedy.ours}”</div>
            </div>
            <div>
              <div className="small faint" style={{ marginBottom: 6 }}>Greedy chat reply · transformers</div>
              <div style={{ fontFamily: 'var(--serif)', fontSize: 18 }}>“{v.greedy.reference}”</div>
            </div>
          </div>
          <p className="small muted" style={{ marginBottom: 0 }}>
            Prompt: <i>{v.greedy.prompt}</i> — token sequences {v.greedy.identical ? <b className="status-pass">identical</b> : <b className="status-fail">differ</b>} over {v.greedy.tokensCompared} tokens.
          </p>
        </div>
      )}

      {b && (
        <div className="grid cols-2">
          <div className="card" data-testid="qwen3-bench">
            <h2>Decoding speed <span className="sub">{b.cpuCount}-core cloud CPU, float32, greedy, {b.promptTokens}-token prompt</span></h2>
            <BarChart
              unit="tok/s"
              rows={[
                { label: 'NumPy engine · KV cache', value: b.kvCache.decodeTokensPerSecond, tone: 'best' },
                { label: 'NumPy engine · end-to-end incl. prefill', value: e2e, tone: 'gpu' },
                ...(b.transformers ? [{ label: `transformers ${b.transformers.version} · end-to-end`, value: b.transformers.endToEndTokensPerSecond, tone: 'cpu' as const }] : []),
                { label: 'NumPy engine · no KV cache (recompute)', value: b.noCache.decodeTokensPerSecond, tone: 'gpu' },
              ]}
            />
            <p className="small faint" style={{ marginBottom: 0 }}>
              Recorded in this project's build container ({b.platform}, NumPy {b.numpy}); your machine will differ. Reproduce with{' '}
              <code>npm run qwen3:bench</code>.
            </p>
          </div>
          <div className="card">
            <h2>Footprint</h2>
            <dl className="kv">
              <dt>Parameters</dt><dd>{b.parameters.toLocaleString()}</dd>
              <dt>Weights in RAM</dt><dd>{(b.weightBytes / 2 ** 30).toFixed(2)} GiB (float32)</dd>
              <dt>Load time</dt><dd>{b.loadSeconds.toFixed(1)} s (memory-mapped safetensors, bf16 → f32)</dd>
              <dt>Prefill</dt><dd>{b.kvCache.prefillMs.toFixed(0)} ms for {b.promptTokens} tokens</dd>
              <dt>KV cache @ 4,096 tok</dt><dd>{(b.kvCacheBytesAt4096 / 2 ** 20).toFixed(0)} MiB (28 layers × 8 KV heads × 128 × 2)</dd>
            </dl>
          </div>
        </div>
      )}

      <div className="card">
        <h2>What changes from GPT-2 to Qwen3 <span className="sub">both engines are implemented in this repository</span></h2>
        <table className="data">
          <thead><tr><th></th><th>GPT-2-style model (browser, WebGPU)</th><th>Qwen3-0.6B (Python, NumPy)</th></tr></thead>
          <tbody>{DIFFS.map(([k, a, c]) => <tr key={k}><td className="muted">{k}</td><td>{a}</td><td>{c}</td></tr>)}</tbody>
        </table>
      </div>

      <div className="card">
        <h2>Run it <span className="sub">Python 3.10+, NumPy; ~3 GB RAM</span></h2>
        <pre className="log" style={{ maxHeight: 'none' }}>{`pip install numpy regex
npm run qwen3:download        # 1.5 GB from Hugging Face
npm run qwen3:chat            # interactive chat in the terminal

# or directly
cd python
python -m qwen3.generate --chat "Explain KV caching in one sentence."
python -m qwen3.generate --prompt "The capital of France is" --temperature 0
python -m qwen3.validate      # needs torch + transformers, compares with Hugging Face`}</pre>
      </div>
    </div>
  );
}
