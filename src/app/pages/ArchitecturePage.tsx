import { useState } from 'react';
import { headDim, kvCacheBytes } from '../../core/config/modelConfig';
import { GpuEngine } from '../../gpu/model/gpuEngine';
import { fmtBytes, useManager } from '../hooks/store';

const COLORS: Record<string, string> = {
  embed: '#5b84f5', ln: '#9d7aff', attn: '#3ccf91', mlp: '#f5b841', head: '#ff8a65', kv: '#4dd0e1',
};

function Block({ x, y, w, h, color, title, sub }: { x: number; y: number; w: number; h: number; color: string; title: string; sub?: string }) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={8} fill={`${color}22`} stroke={color} />
      <text x={x + w / 2} y={y + (sub ? h / 2 - 3 : h / 2 + 4)} textAnchor="middle" fill="#e6e9f0" fontSize={12.5} fontWeight={600}>{title}</text>
      {sub && <text x={x + w / 2} y={y + h / 2 + 13} textAnchor="middle" fill="#8a93a8" fontSize={10.5} fontFamily="monospace">{sub}</text>}
    </g>
  );
}

export function ArchitecturePage() {
  const s = useManager();
  const [planMode, setPlanMode] = useState<'decode' | 'prefill'>('decode');
  const c = s.model?.config;
  if (!c) return <div className="page"><div className="card muted">Load a model to explore its architecture.</div></div>;
  const hd = headDim(c);
  const plan = s.engine instanceof GpuEngine ? s.engine.planSummary()[planMode] : null;
  const W = 760;
  const bx = 190;
  const bw = 380;
  const arrow = (y1: number, y2: number) => <line x1={W / 2} y1={y1} x2={W / 2} y2={y2} stroke="#5c6479" markerEnd="url(#arr)" />;

  return (
    <div className="page">
      <section>
        <div className="eyebrow">Architecture</div>
        <h1 className="display">A decoder-only Transformer, <i>dispatch by dispatch</i>.</h1>
        <p className="lede">Data flow and tensor shapes of the loaded model, how the KV cache turns decoding into matrix–vector products, and the exact list of compute dispatches the engine records per token.</p>
      </section>
      <div className="grid cols-2">
        <div className="card">
          <h2>Transformer data flow <span className="sub">shapes for a pass over T new tokens</span></h2>
          <div className="diagram-scroll" data-scroll-x>
          <svg viewBox={`0 0 ${W} 640`} width="100%" role="img" aria-label="Transformer architecture diagram">
            <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#5c6479" /></marker></defs>
            <Block x={bx} y={10} w={bw} h={40} color={COLORS.embed} title="token ids" sub={`[T]  (byte-level BPE, vocab ${c.vocabSize})`} />
            {arrow(50, 70)}
            <Block x={bx} y={70} w={bw} h={46} color={COLORS.embed} title="wte[token] + wpe[pos0 + t]" sub={`x: [T, ${c.dModel}]`} />
            {arrow(116, 140)}
            <rect x={bx - 30} y={140} width={bw + 60} height={370} rx={12} fill="none" stroke="#2e3548" strokeDasharray="5 4" />
            <text x={bx - 20} y={158} fill="#8a93a8" fontSize={11}>× {c.nLayers} layers (pre-LN)</text>
            <Block x={bx} y={166} w={bw} h={36} color={COLORS.ln} title="LayerNorm 1" />
            {arrow(202, 218)}
            <Block x={bx} y={218} w={bw} h={44} color={COLORS.attn} title="QKV projection" sub={`[T, ${c.dModel}] → [T, ${3 * c.dModel}]`} />
            {arrow(262, 278)}
            <Block x={bx} y={278} w={bw} h={52} color={COLORS.attn} title={`causal attention, ${c.nHeads} heads × ${hd}`} sub="softmax(q·kᵀ/√d + mask)·v  over KV cache" />
            <Block x={bx + bw + 40} y={278} w={150} h={52} color={COLORS.kv} title="KV cache" sub={`[${c.nHeads}, ${c.contextLength}, ${hd}] ×2×L`} />
            <line x1={bx + bw} y1={304} x2={bx + bw + 40} y2={304} stroke={COLORS.kv} strokeDasharray="3 3" />
            {arrow(330, 346)}
            <Block x={bx} y={346} w={bw} h={36} color={COLORS.attn} title="output projection + residual" />
            {arrow(382, 398)}
            <Block x={bx} y={398} w={bw} h={36} color={COLORS.ln} title="LayerNorm 2" />
            {arrow(434, 450)}
            <Block x={bx} y={450} w={bw} h={46} color={COLORS.mlp} title="MLP: GELU(x W₁ + b₁) W₂ + b₂ + residual" sub={`${c.dModel} → ${c.dFF} → ${c.dModel}`} />
            {arrow(510, 530)}
            <Block x={bx} y={530} w={bw} h={36} color={COLORS.ln} title="final LayerNorm (last position)" />
            {arrow(566, 584)}
            <Block x={bx} y={584} w={bw} h={46} color={COLORS.head} title="LM head (tied: x · wteᵀ) → sampling" sub={`logits [${c.vocabSize}] → argmax / top-k on GPU`} />
          </svg>
          </div>
        </div>
        <div className="card">
          <h2>KV caching</h2>
          <p className="small">
            Each attention layer keeps the keys and values of every processed position in GPU buffers laid out <code>[head, position, head_dim]</code>.
            A <b>prefill</b> pass processes the whole prompt (T tokens) with tiled matmuls and appends T rows to every layer’s cache.
            Every <b>decode</b> step then processes exactly one new token: its query attends to all cached keys, and its own key/value are appended at
            position <code>pos0</code>. Per-token work becomes O(context) for attention instead of recomputing the full O(context²) prefix, and matrix
            products become matrix-vector products (bandwidth-bound — which is why FP16/INT8 weight storage matters).
          </p>
          <dl className="kv">
            <dt>Cache size</dt><dd>2 × {c.nLayers} × {c.contextLength} × {c.dModel} × 4 B = {fmtBytes(kvCacheBytes(c))}</dd>
            <dt>Current position</dt><dd>{s.engine?.position ?? 0} / {c.contextLength}</dd>
            <dt>Reuse</dt><dd>Prompts that extend the cached tokens only prefill the new suffix</dd>
          </dl>
          <h2 style={{ marginTop: 16 }}>Embeddings</h2>
          <p className="small">
            Token embedding <code>wte [{c.vocabSize}, {c.dModel}]</code> plus learned positions <code>wpe [{c.contextLength}, {c.dModel}]</code>. The same <code>wte</code> matrix is reused
            (transposed) as the output projection, so the LM head is a matrix-vector product against {c.vocabSize} contiguous rows.
          </p>
          <h2 style={{ marginTop: 16 }}>Feed-forward</h2>
          <p className="small">Two linear layers ({c.dModel}→{c.dFF}→{c.dModel}) with tanh-approximated GELU. Bias, GELU and the residual add are fused into the matmul epilogue in the optimized plan.</p>
        </div>
      </div>
      <div className="card">
        <h2>
          Execution plan <span className="sub">{plan ? `${plan.length} dispatches per ${planMode} pass, recorded into one command buffer` : 'available with the WebGPU backend'}</span>
        </h2>
        {plan && (
          <>
            <div className="row" style={{ marginBottom: 10 }}>
              <button className={`btn small ${planMode === 'decode' ? 'primary' : ''}`} onClick={() => setPlanMode('decode')}>decode (1 token)</button>
              <button className={`btn small ${planMode === 'prefill' ? 'primary' : ''}`} onClick={() => setPlanMode('prefill')}>prefill (T tokens)</button>
            </div>
            <div className="chips" data-testid="exec-plan">
              {plan.map((p, i) => (
                <span key={i} className="chip" title={p.category}>{i + 1}. {p.label} <span className="faint">· {p.category}</span></span>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
