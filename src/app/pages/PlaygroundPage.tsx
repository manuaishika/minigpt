/**
 * Inference Studio. A base-model document editor: the prompt and every
 * generated token form one continuous document. Each generated token is drawn
 * with its surprisal (or entropy) as a heat tint, and can be inspected to see
 * the candidates the GPU returned, its probability and its latency.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { generate, type GenerationStats, type TokenEvent } from '../../core/generation/generator';
import { DEFAULT_SAMPLING, type SamplingParams } from '../../core/generation/sampling';
import { GpuEngine } from '../../gpu/model/gpuEngine';
import { Sparkline } from '../components/Sparkline';
import { type ModelEntry, fetchModelIndex, fmtMs, manager, navigate, pushStats, setTranscript, useManager } from '../hooks/store';

type Segment = { kind: 'prompt'; ids: number[]; text: string } | { kind: 'gen'; ev: TokenEvent };
type Heat = 'surprisal' | 'entropy' | 'off';

const SHAKESPEARE = [
  { label: 'Romeo', text: 'ROMEO:\nO, she doth teach the torches to burn bright!' },
  { label: 'Richard III', text: 'KING RICHARD III:\nNow is the winter of our discontent' },
  { label: 'Citizen', text: 'First Citizen:\nWe are accounted poor citizens' },
  { label: 'Juliet', text: 'JULIET:\n' },
];
const GENERIC = [
  { label: 'Turing', text: 'Alan Turing was a' },
  { label: 'GPUs', text: 'Graphics processors are fast because' },
  { label: 'Story', text: 'Once upon a time, in a small village by the sea,' },
];

const visible = (t: string) => t.replace(/ /g, '␣').replace(/\n/g, '↵\n').replace(/\t/g, '⇥');

function heatStyle(ev: TokenEvent, heat: Heat): React.CSSProperties | undefined {
  if (heat === 'off' || ev.prob === undefined) return undefined;
  if (heat === 'surprisal') {
    const s = -Math.log(Math.max(ev.prob, 1e-9));
    return { background: `rgba(var(--heat), ${Math.min(1, s / 6) * 0.55})` };
  }
  const h = ev.entropy ?? 0;
  return { background: `rgba(157, 180, 255, ${Math.min(1, h / 3.5) * 0.5})` };
}

export function PlaygroundPage() {
  const s = useManager();
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [prompt, setPrompt] = useState(SHAKESPEARE[0].text);
  const [params, setParams] = useState<SamplingParams>(DEFAULT_SAMPLING);
  const [maxTokens, setMaxTokens] = useState(120);
  const [heat, setHeat] = useState<Heat>('surprisal');
  const [busy, setBusy] = useState(false);
  const [stats, setStats] = useState<GenerationStats | null>(null);
  const [selected, setSelected] = useState<number | null>(null); // index into gen events
  const [hovered, setHovered] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchModelIndex().then(setModels).catch(() => setModels([]));
  }, []);

  const events = useMemo(() => segments.flatMap((x) => (x.kind === 'gen' ? [x.ev] : [])), [segments]);
  const allIds = useMemo(() => segments.flatMap((x) => (x.kind === 'gen' ? [x.ev.id] : x.ids)), [segments]);
  const promptCount = allIds.length - events.length;

  useEffect(() => {
    setTranscript({ ids: allIds, events, running: busy });
  }, [allIds, events, busy]);
  useEffect(() => {
    if (busy) bodyRef.current?.scrollTo({ top: bodyRef.current.scrollHeight });
  }, [segments, busy]);

  const ready = s.status === 'ready' && !!s.engine && !!s.tokenizer;
  const tok = s.tokenizer;
  const isShakespeare = (s.model?.manifest.name ?? '').includes('shakespeare');
  const presets = isShakespeare ? SHAKESPEARE : GENERIC;
  const ctx = s.model?.config.contextLength ?? 256;

  async function run() {
    if (!ready || busy || !tok) return;
    const engine = s.engine!;
    setError(null);
    const addition = prompt;
    let addIds = tok.encode(addition);
    if (!segments.length && !addIds.length && tok.eosTokenId !== null) addIds = [tok.eosTokenId];
    const base = allIds;
    const fullIds = [...base, ...addIds];
    const segs: Segment[] = addIds.length ? [...segments, { kind: 'prompt', ids: addIds, text: addition }] : [...segments];
    setSegments(segs);
    setPrompt('');
    setStats(null);
    setSelected(null);
    const ac = new AbortController();
    abortRef.current = ac;
    setBusy(true);
    manager.busy = true;
    try {
      const res = await generate(engine, tok, fullIds, {
        maxNewTokens: maxTokens,
        sampling: params,
        signal: ac.signal,
        cache: manager.cache,
        captureCandidates: 10,
        deviceTopKLimit: engine instanceof GpuEngine ? engine.options.maxTopK : 64,
        onToken: (ev) => setSegments((cur) => [...cur, { kind: 'gen', ev }]),
      });
      setStats(res.stats);
      if (res.stats.truncatedPrompt) setError(`The document exceeded the ${ctx}-token context; the oldest tokens were dropped from the model's view.`);
      const mem = engine.memory();
      pushStats({ ...res.stats, at: new Date().toISOString(), memory: { weights: mem.weightsBytes, activations: mem.activationsBytes, kv: mem.kvCacheBytes, scratch: mem.scratchBytes, total: mem.totalBytes } });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      manager.busy = false;
      abortRef.current = null;
    }
  }

  function clear() {
    setSegments([]);
    setStats(null);
    setSelected(null);
    setError(null);
    manager.cache.tokens = [];
    s.engine?.reset();
  }

  async function switchModel(id: string) {
    const m = models.find((x) => x.id === id);
    if (!m) return;
    clear();
    try {
      await manager.loadUrl(m.path, s.backend ?? 'webgpu');
    } catch (e) {
      setError(`could not load ${m.name}: ${(e as Error).message}${m.id === 'gpt2' ? ' — GPT-2 is not bundled; run `npm run import:gpt2` locally.' : ''}`);
    }
  }

  const set = <K extends keyof SamplingParams>(k: K, v: SamplingParams[K]) => setParams((p) => ({ ...p, [k]: v }));
  const focus = hovered ?? selected ?? (events.length ? events.length - 1 : null);
  const fev = focus !== null ? events[focus] : undefined;
  const plan = s.engine instanceof GpuEngine ? s.engine.planSummary().decode.length : null;
  const lastGpu = [...events].reverse().find((e) => e.gpuMs !== undefined)?.gpuMs;

  let genIndex = -1;
  return (
    <div className="page">
      <section className="hero">
        <div>
          <div className="eyebrow">Inference studio</div>
          <h1 className="display">
            A Transformer, running <i>on your GPU</i>, one shader at a time.
          </h1>
          <p className="lede">
            Every operation — embeddings, LayerNorm, attention over a KV cache, the MLP and token selection — is a hand-written WGSL compute shader.
            Tokens below are tinted by how surprising they were to the model; hover or tap any of them to see the alternatives the GPU ranked.
          </p>
        </div>
        <div className="proof">
          <div><b>{plan ?? '—'}</b>dispatches / token</div>
          <div><b>{lastGpu !== undefined ? lastGpu.toFixed(1) : '—'}</b>GPU ms / token</div>
          <div>
            <b>{s.model ? `${(s.model.manifest.parameterCount / 1e6).toFixed(1)}M` : '—'}</b>
            <a href="#hardware" onClick={() => navigate('hardware')}>verified vs NumPy →</a>
          </div>
        </div>
      </section>

      <div className="studio">
        <div className="doc">
          <div className="doc-head">
            <span>Document</span>
            <span className="faint mono">{allIds.length}/{ctx} tokens</span>
            <div className="grow" />
            {heat !== 'off' && (
              <span className="legend">
                {heat === 'surprisal' ? 'expected' : 'certain'} <span className="ramp" style={heat === 'entropy' ? { background: 'linear-gradient(90deg, rgba(157,180,255,0), rgba(157,180,255,0.55))' } : undefined} />{' '}
                {heat === 'surprisal' ? 'surprising' : 'uncertain'}
              </span>
            )}
            <div className="seg">
              {(['surprisal', 'entropy', 'off'] as Heat[]).map((h) => (
                <button key={h} className={heat === h ? 'on' : ''} onClick={() => setHeat(h)}>{h}</button>
              ))}
            </div>
          </div>

          {stats && (
            <div className="doc-head mono" style={{ fontSize: 11.5, gap: 16, flexWrap: 'wrap' }} data-testid="gen-stats">
              <span>{stats.generatedTokens} tokens</span>
              <span>{stats.decodeTokensPerSecond.toFixed(1)} tok/s</span>
              <span>TTFT {fmtMs(stats.timeToFirstTokenMs)}</span>
              <span>prefill {stats.prefillTokens} tok{stats.reusedTokens ? ` (+${stats.reusedTokens} cached)` : ''} · {fmtMs(stats.prefillMs)}</span>
              {stats.gpuMs !== undefined && <span>GPU total {fmtMs(stats.gpuMs)}</span>}
              <span>readback {stats.readbackMode}</span>
              <span>stop: {stats.stopReason}</span>
              <span>{s.backend === 'webgpu' ? 'WebGPU' : 'CPU'}</span>
            </div>
          )}

          <div className="doc-body" ref={bodyRef} data-testid="model-output" onMouseLeave={() => setHovered(null)}>
            {!ready && <BootPanel />}
            {ready && segments.length === 0 && (
              <div className="empty-doc">
                {isShakespeare
                  ? 'Start a scene below. This 5.3M-parameter model was trained from scratch on ~1 MB of Shakespeare, so it continues text in that voice — it is a base model, not an assistant.'
                  : 'Write the beginning of a document; the model continues it.'}
              </div>
            )}
            {segments.map((seg, i) => {
              if (seg.kind === 'prompt') return <span key={i} className="prompt">{seg.text}</span>;
              genIndex++;
              const gi = genIndex;
              return (
                <span
                  key={i}
                  className={`tok ${selected === gi ? 'sel' : ''}`}
                  style={heatStyle(seg.ev, heat)}
                  onMouseEnter={() => setHovered(gi)}
                  onClick={() => setSelected(selected === gi ? null : gi)}
                >
                  {seg.ev.text}
                </span>
              );
            })}
            {busy && <span className="cursor" />}
          </div>

          <div className="composer">
            {error && <div className="banner warn small">{error}</div>}
            <textarea
              data-testid="prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) void run();
              }}
              placeholder={segments.length ? 'Add text, or press Generate to keep going…' : 'Begin a document…'}
            />
            <div className="row composer-actions">
              <button className="btn primary" disabled={!ready || busy} onClick={() => void run()} data-testid="generate">
                {segments.length ? 'Continue' : 'Generate'}<span className="kbd" style={{ borderColor: 'rgba(11,18,48,0.25)', color: 'rgba(11,18,48,0.6)' }}>⌃↵</span>
              </button>
              <button className="btn danger" disabled={!busy} onClick={() => abortRef.current?.abort()} data-testid="stop">Stop</button>
              <button className="btn ghost" disabled={busy} onClick={clear} data-testid="clear">Clear</button>
              <div className="grow" />
              <div className="presets" data-scroll-x>
                {presets.map((p) => (
                  <button key={p.label} className="btn small ghost" disabled={busy} onClick={() => setPrompt(p.text)}>{p.label}</button>
                ))}
              </div>
            </div>
          </div>
        </div>

        <aside className="rail">
          {/* On phones this card becomes a bottom sheet while a token is selected (see .inspector.open in styles.css). */}
          <div className={`card inspector ${selected !== null ? 'open' : ''}`} data-testid="inspector">
            <div className="sheet-grip" aria-hidden />
            <h3>
              Token inspector
              <span className="row" style={{ gap: 10 }}>
                <span className="mono" style={{ textTransform: 'none', letterSpacing: 0 }}>{fev ? `#${fev.position}` : ''}</span>
                {selected !== null && (
                  <button className="btn small ghost sheet-close" onClick={() => setSelected(null)} aria-label="Close token inspector" data-testid="inspector-close">✕</button>
                )}
              </span>
            </h3>
            {!fev ? (
              <div className="small faint">Generate, then hover or tap a token.</div>
            ) : (
              <>
                <div style={{ fontFamily: 'var(--mono)', fontSize: 20, marginBottom: 8, whiteSpace: 'pre' }}>{visible(fev.text) || '∅'}</div>
                <dl className="kv" style={{ marginBottom: 12 }}>
                  <dt>probability</dt><dd>{fev.prob !== undefined ? `${(fev.prob * 100).toFixed(1)} %` : '—'}</dd>
                  <dt>surprisal</dt><dd>{fev.prob !== undefined ? `${(-Math.log2(Math.max(fev.prob, 1e-12))).toFixed(2)} bits` : '—'}</dd>
                  <dt>entropy</dt><dd>{fev.entropy !== undefined ? `${(fev.entropy / Math.LN2).toFixed(2)} bits` : '—'}</dd>
                  <dt>latency</dt><dd>{fev.wallMs.toFixed(1)} ms{fev.gpuMs !== undefined ? ` · GPU ${fev.gpuMs.toFixed(1)}` : ''}</dd>
                </dl>
                {fev.candidates && tok && (
                  <div className="cand">
                    {fev.candidates.map((c) => (
                      <div key={c.id} style={{ display: 'contents' }}>
                        <div className={`lbl ${c.id === fev.id ? 'chosen' : ''}`}>
                          <i style={{ width: `${Math.max(2, c.prob * 100)}%` }} />
                          <span>{visible(tok.decode([c.id]))}</span>
                        </div>
                        <div className="p">{(c.prob * 100).toFixed(1)}%</div>
                      </div>
                    ))}
                  </div>
                )}
                <div className="small faint" style={{ marginTop: 8 }}>
                  {fev.exact ? 'Exact softmax over the full vocabulary.' : `Top candidates returned by the GPU top-k kernel; probabilities renormalised over that set${params.temperature > 0 ? ` at T=${params.temperature}` : ' (T=1)'}.`}
                </div>
              </>
            )}
          </div>

          <div className="card">
            <h3>Per-token telemetry</h3>
            <Sparkline
              height={58}
              highlight={focus}
              format={(v) => `${v.toFixed(1)} ms`}
              series={[
                { label: 'wall', values: events.map((e) => e.wallMs), color: '#9db4ff', fill: true },
                { label: 'GPU', values: events.map((e) => e.gpuMs), color: '#5fd6a4' },
              ]}
            />
            <div style={{ height: 10 }} />
            <Sparkline
              height={46}
              highlight={focus}
              format={(v) => `${v.toFixed(2)} bits`}
              series={[
                { label: 'surprisal', values: events.map((e) => (e.prob !== undefined ? -Math.log2(Math.max(e.prob, 1e-12)) : undefined)), color: 'rgb(255,148,92)', fill: true },
                { label: 'entropy', values: events.map((e) => (e.entropy !== undefined ? e.entropy / Math.LN2 : undefined)), color: '#c3b5ff' },
              ]}
            />
            <div style={{ marginTop: 12 }}>
              <div className="row small" style={{ justifyContent: 'space-between' }}>
                <span className="faint">KV cache</span>
                <span className="mono faint">{allIds.length} / {ctx}</span>
              </div>
              <div style={{ display: 'flex', height: 8, borderRadius: 4, overflow: 'hidden', background: 'var(--surface-3)', marginTop: 5 }}>
                <div style={{ width: `${(100 * promptCount) / ctx}%`, background: 'var(--faint)' }} title="prompt" />
                <div style={{ width: `${(100 * events.length) / ctx}%`, background: 'var(--accent)' }} title="generated" />
              </div>
              <div className="row small faint" style={{ gap: 12, marginTop: 4 }}>
                <span>■ prompt</span><span style={{ color: 'var(--accent)' }}>■ generated</span><span>□ free</span>
              </div>
            </div>
          </div>

          <div className="card">
            <h3>Sampling</h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="field">
                <label>Model</label>
                <select value={s.model?.manifest.name ?? ''} onChange={(e) => void switchModel(e.target.value)} disabled={busy} data-testid="model-select">
                  {models.filter((m) => m.kind === 'trained').map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                  {s.model && !models.some((m) => m.id === s.model!.manifest.name) && <option value={s.model.manifest.name}>{s.model.manifest.name}</option>}
                </select>
              </div>
              <div className="field">
                <label>Temperature <b>{params.temperature === 0 ? 'greedy' : params.temperature.toFixed(2)}</b></label>
                <input type="range" min={0} max={2} step={0.05} value={params.temperature} onChange={(e) => set('temperature', +e.target.value)} data-testid="temperature" />
              </div>
              <div className="field">
                <label>Top-k <b>{params.topK || 'off'}</b></label>
                <input type="range" min={0} max={64} step={1} value={params.topK} onChange={(e) => set('topK', +e.target.value)} />
              </div>
              <div className="field">
                <label>Top-p <b>{params.topP.toFixed(2)}</b></label>
                <input type="range" min={0.05} max={1} step={0.01} value={params.topP} onChange={(e) => set('topP', +e.target.value)} />
              </div>
              <div className="field">
                <label>Repetition penalty <b>{params.repetitionPenalty.toFixed(2)}</b></label>
                <input type="range" min={1} max={2} step={0.01} value={params.repetitionPenalty} onChange={(e) => set('repetitionPenalty', +e.target.value)} />
              </div>
              <div className="field">
                <label>Max new tokens <b>{maxTokens}</b></label>
                <input type="range" min={1} max={ctx - 1} step={1} value={maxTokens} onChange={(e) => setMaxTokens(+e.target.value)} data-testid="max-tokens" />
              </div>
              <div className="field">
                <label>Seed</label>
                <input type="number" value={params.seed} onChange={(e) => set('seed', Math.floor(+e.target.value))} />
              </div>
              <div className="small faint">
                Readback per token: greedy → top-10 (80 B), top-k ≤ 64 → k candidates, else full logits ({s.model ? `${((4 * s.model.config.vocabSize) / 1024).toFixed(0)} KiB` : '—'}).
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

function BootPanel() {
  const s = useManager();
  const steps = s.log.slice(-6);
  return (
    <div className="boot" data-testid="boot">
      <div className="eyebrow" style={{ marginBottom: 6 }}>Booting engine</div>
      {steps.map((l, i) => (
        <div key={i} className="step"><span className="s">✓</span><span>{l.slice(9)}</span></div>
      ))}
      {s.boot && (
        <div className="step now">
          <span className="s">●</span>
          <span style={{ flex: 1 }}>
            {s.boot.phase}
            {s.boot.progress !== null && (
              <span className="bar" style={{ display: 'block', marginTop: 6, maxWidth: 360 }}><div style={{ width: `${s.boot.progress * 100}%` }} /></span>
            )}
          </span>
        </div>
      )}
      {s.status === 'error' && <div className="status-fail">{s.error}</div>}
    </div>
  );
}
