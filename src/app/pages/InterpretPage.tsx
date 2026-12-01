/**
 * Interpretability: attention patterns for every layer and head, attention of
 * a chosen token over its context, and a logit lens over the residual stream.
 * Computed with the CPU reference engine (matches the GPU within ~2e-6) so the
 * GPU engine needs no extra readback kernels.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { type Analysis, analyze, attentionMatrix, logitLens } from '../../cpu/reference/interp';
import { getTranscript, navigate, useManager, useTranscript } from '../hooks/store';

const visible = (t: string) => t.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥');
const SAMPLE = 'ROMEO:\nBut soft, what light through yonder window breaks?\nIt is the east, and Juliet is the sun.';

/** value in [0,1] -> RGBA in a dark-to-accent ramp (sqrt for visibility of small weights). */
function ramp(v: number): [number, number, number] {
  const t = Math.sqrt(Math.max(0, Math.min(1, v)));
  return [Math.round(12 + t * (157 - 12) + t * t * 60), Math.round(13 + t * (180 - 13) + t * t * 40), Math.round(16 + t * (255 - 16))];
}

/** 99th percentile of the visible (causal) entries: colour scale reference so structure is visible at any length. */
function scaleOf(m: Float32Array, T: number): number {
  const v: number[] = [];
  for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) v.push(m[i * T + j]);
  v.sort((a, b) => a - b);
  return Math.max(1e-6, v[Math.floor(v.length * 0.99)] ?? 1);
}

function drawMatrix(c: HTMLCanvasElement, m: Float32Array, T: number, selRow: number | null): void {
  const sc = scaleOf(m, T);
  c.width = T;
  c.height = T;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(T, T);
  for (let i = 0; i < T; i++) {
    for (let j = 0; j < T; j++) {
      const o = (i * T + j) * 4;
      if (j > i) {
        img.data.set([8, 9, 11, 255], o);
        continue;
      }
      const [r, g, b] = ramp(m[i * T + j] / sc);
      const dim = selRow !== null && i !== selRow ? 0.55 : 1;
      img.data.set([r * dim, g * dim, b * dim, 255], o);
    }
  }
  ctx.putImageData(img, 0, 0);
}

function Matrix({ m, T, selRow, onHover, onPick }: { m: Float32Array; T: number; selRow: number | null; onHover?: (c: { i: number; j: number; x: number; y: number } | null) => void; onPick?: (i: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (ref.current) drawMatrix(ref.current, m, T, selRow);
  }, [m, T, selRow]);
  const cell = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect();
    const j = Math.floor(((e.clientX - r.left) / r.width) * T);
    const i = Math.floor(((e.clientY - r.top) / r.height) * T);
    return { i: Math.min(T - 1, Math.max(0, i)), j: Math.min(T - 1, Math.max(0, j)), x: e.clientX - r.left, y: e.clientY - r.top };
  };
  return (
    <canvas
      ref={ref}
      style={{ aspectRatio: '1 / 1' }}
      onMouseMove={onHover ? (e) => onHover(cell(e)) : undefined}
      onMouseLeave={onHover ? () => onHover(null) : undefined}
      onClick={onPick ? (e) => onPick(cell(e).i) : undefined}
    />
  );
}

export function InterpretPage() {
  const s = useManager();
  const tr = useTranscript();
  const [source, setSource] = useState<'studio' | 'custom'>(getTranscript().ids.length ? 'studio' : 'custom');
  const [text, setText] = useState(SAMPLE);
  const [an, setAn] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false);
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState<number | 'mean'>('mean');
  const [q, setQ] = useState<number | null>(null);
  const [hover, setHover] = useState<{ i: number; j: number; x: number; y: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const tok = s.tokenizer;
  const model = s.model;

  function run() {
    if (!model || !tok) return;
    let ids = source === 'studio' ? getTranscript().ids : tok.encode(text);
    if (!ids.length) {
      setErr(source === 'studio' ? 'The Studio document is empty — generate something first, or analyse custom text.' : 'Enter some text.');
      return;
    }
    ids = ids.slice(-Math.min(model.config.contextLength, 160));
    setErr(null);
    setBusy(true);
    setTimeout(() => {
      try {
        const a = analyze(model, ids);
        setAn(a);
        setQ(ids.length - 1);
        // Start on the most focused head (highest mean of per-query max attention, excluding the first two rows).
        let best = { l: 0, h: 0, score: -1 };
        const T = ids.length;
        a.attn.forEach((hs, l) =>
          hs.forEach((m, h) => {
            let sc = 0;
            for (let i = 2; i < T; i++) {
              let mx = 0;
              for (let j = 1; j <= i; j++) mx = Math.max(mx, m[i * T + j]);
              sc += mx;
            }
            if (sc > best.score) best = { l, h, score: sc };
          }),
        );
        setLayer(best.l);
        setHead(best.h);
      } catch (e) {
        setErr((e as Error).message);
      } finally {
        setBusy(false);
      }
    }, 20);
  }

  useEffect(() => {
    if (model && tok && !an) run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, tok]);

  const T = an?.tokens.length ?? 0;
  const pieces = useMemo(() => (an && tok ? an.tokens.map((id) => tok.decode([id])) : []), [an, tok]);
  const mat = useMemo(() => (an ? attentionMatrix(an, layer, head) : null), [an, layer, head]);
  const lens = useMemo(() => (an && q !== null ? logitLens(an, q, 5) : null), [an, q]);
  const minis = useMemo(() => (an ? an.attn.map((hs) => hs) : []), [an]);
  const rowMax = useMemo(() => {
    if (!mat || q === null) return 0;
    let m = 0;
    for (let j = 0; j < q; j++) m = Math.max(m, mat[q * T + j]); // exclude self for a more informative scale
    return m || mat[q * T + q];
  }, [mat, q, T]);

  if (!model || !tok) return <div className="page"><div className="card muted">Load a model with a tokenizer to explore its internals.</div></div>;

  return (
    <div className="page">
      <section>
        <div className="eyebrow">Interpretability</div>
        <h1 className="display">What the model <i>attends to</i>, and what it believes at each layer.</h1>
        <p className="lede">
          Attention probabilities for every layer and head, and a logit lens: the final LayerNorm and unembedding applied to the residual stream after
          each layer. Computed by the CPU reference engine, which agrees with the GPU engine to ~2·10⁻⁶ on logits.
        </p>
      </section>

      <div className="card">
        <div className="row">
          <div className="seg">
            <button className={source === 'studio' ? 'on' : ''} onClick={() => setSource('studio')}>Studio document ({tr.ids.length} tok)</button>
            <button className={source === 'custom' ? 'on' : ''} onClick={() => setSource('custom')}>Custom text</button>
          </div>
          <div className="grow" />
          {an && <span className="small faint mono">{T} tokens · {an.nLayers}×{an.nHeads} heads · {an.ms.toFixed(0)} ms</span>}
          <button className="btn primary" onClick={run} disabled={busy} data-testid="analyze">{busy ? 'Analysing…' : 'Analyse'}</button>
        </div>
        {source === 'custom' && (
          <textarea value={text} onChange={(e) => setText(e.target.value)} style={{ marginTop: 12, fontFamily: 'var(--serif)', fontSize: 18, minHeight: 70 }} />
        )}
        {source === 'studio' && !tr.ids.length && (
          <p className="small muted" style={{ marginBottom: 0 }}>The Studio document is empty. <a href="#playground" onClick={() => navigate('playground')}>Generate something</a> or switch to custom text.</p>
        )}
        {err && <div className="banner warn small" style={{ marginTop: 10 }}>{err}</div>}
        {T > 0 && <p className="small faint" style={{ marginBottom: 0 }}>Analysis covers the last {T} tokens (at most 160 for interactivity).</p>}
      </div>

      {an && mat && (
        <>
          <div className="card">
            <h2>
              Attention from <span className="mono" style={{ fontSize: 16, color: 'var(--accent)' }}>“{q !== null ? visible(pieces[q]) : ''}”</span>
              <span className="sub">layer {layer} · {head === 'mean' ? 'mean of heads' : `head ${head}`} · shading relative to the strongest attended token · click any token to make it the query</span>
            </h2>
            <div style={{ fontFamily: 'var(--serif)', fontSize: 19, lineHeight: 1.7, whiteSpace: 'pre-wrap' }} data-testid="attn-text">
              {pieces.map((p, j) => {
                const w = q !== null && j <= q ? mat[q * T + j] : 0;
                const rel = rowMax > 0 ? w / rowMax : 0;
                return (
                  <span
                    key={j}
                    onClick={() => setQ(j)}
                    title={q !== null && j <= q ? `${(w * 100).toFixed(1)}%` : undefined}
                    style={{
                      cursor: 'pointer', borderRadius: 3,
                      background: j === q ? 'transparent' : `rgba(157, 180, 255, ${(Math.sqrt(rel) * 0.75).toFixed(3)})`,
                      boxShadow: j === q ? '0 0 0 1.5px var(--accent)' : undefined,
                      color: q !== null && j > q ? 'var(--faint)' : undefined,
                    }}
                  >
                    {p}
                  </span>
                );
              })}
            </div>
          </div>

          <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 1.25fr) minmax(0, 1fr)' }}>
            <div className="card">
              <h2>
                Attention matrix <span className="sub">rows = queries, columns = keys; upper triangle masked (causal); colour scaled to the 99th percentile</span>
              </h2>
              <div className="row" style={{ marginBottom: 12 }}>
                <span className="small faint">layer</span>
                <div className="seg">
                  {an.attn.map((_, l) => <button key={l} className={layer === l ? 'on' : ''} onClick={() => setLayer(l)}>{l}</button>)}
                </div>
                <span className="small faint">head</span>
                <div className="seg">
                  <button className={head === 'mean' ? 'on' : ''} onClick={() => setHead('mean')}>mean</button>
                  {an.attn[0].map((_, h) => <button key={h} className={head === h ? 'on' : ''} onClick={() => setHead(h)}>{h}</button>)}
                </div>
              </div>
              <div className="heat-wrap" data-testid="attn-matrix" style={{ maxWidth: 520 }}>
                <Matrix m={mat} T={T} selRow={q} onHover={setHover} onPick={setQ} />
                {hover && hover.j <= hover.i && (
                  <div className="tooltip" style={{ left: Math.min(hover.x + 14, 380), top: hover.y + 14 }}>
                    {`q #${hover.i} "${visible(pieces[hover.i])}"\nk #${hover.j} "${visible(pieces[hover.j])}"\nweight ${(mat[hover.i * T + hover.j] * 100).toFixed(2)}%`}
                  </div>
                )}
              </div>
            </div>

            <div className="card">
              <h2>All heads <span className="sub">{an.nLayers} layers × {an.nHeads} heads — click to inspect; the most focused head is selected first</span></h2>
              <div className="minis" style={{ gridTemplateColumns: `repeat(${an.nHeads}, 1fr)` }}>
                {minis.map((hs, l) =>
                  hs.map((m, h) => (
                    <div key={`${l}-${h}`} className={`mini ${layer === l && head === h ? 'on' : ''}`} onClick={() => { setLayer(l); setHead(h); }}>
                      <Matrix m={m} T={T} selRow={null} />
                      <div className="cap">L{l} · H{h}</div>
                    </div>
                  )),
                )}
              </div>
              <p className="small faint">
                Typical patterns to look for: diagonal stripes (previous-token heads), a bright first column (attention sinks), and vertical lines on
                punctuation or speaker names.
              </p>
            </div>
          </div>

          {lens && q !== null && (
            <div className="card lens" data-testid="logit-lens">
              <h2>
                Logit lens at <span className="mono" style={{ fontSize: 16, color: 'var(--accent)' }}>“{visible(pieces[q])}”</span>
                <span className="sub">
                  top predictions for the next token if the network stopped after each layer
                  {q + 1 < T ? ` · actual next token “${visible(pieces[q + 1])}”` : ''}
                </span>
              </h2>
              <table className="data">
                <thead>
                  <tr>
                    <th>after</th>
                    {[1, 2, 3, 4, 5].map((k) => <th key={k}>#{k}</th>)}
                    {q + 1 < T && <th className="num">p(actual)</th>}
                    {q + 1 < T && <th className="num">rank</th>}
                  </tr>
                </thead>
                <tbody>
                  {lens.map((e) => (
                    <tr key={e.layer}>
                      <td className="mono small">{e.layer === 0 ? 'embedding' : `layer ${e.layer - 1}`}</td>
                      {e.top.map((t) => (
                        <td key={t.id} className="cell" style={{ background: `rgba(157,180,255,${Math.min(0.32, t.prob * 0.5).toFixed(3)})` }}>
                          {visible(tok.decode([t.id]))} <span style={{ color: t.prob > 0.3 ? 'var(--text-2)' : 'var(--faint)' }}>{(t.prob * 100).toFixed(0)}%</span>
                        </td>
                      ))}
                      {q + 1 < T && <td className="num">{((e.targetProb ?? 0) * 100).toFixed(2)}%</td>}
                      {q + 1 < T && <td className="num">{e.targetRank}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
}
