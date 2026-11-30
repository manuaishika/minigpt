import { useEffect, useRef, useState } from 'react';
import { generate, type GenerationStats } from '../../core/generation/generator';
import { DEFAULT_SAMPLING, type SamplingParams } from '../../core/generation/sampling';
import { loadModelFromUrl } from '../../core/model/modelFormat';
import { GpuEngine } from '../../gpu/model/gpuEngine';
import { type ModelEntry, fetchModelIndex, fmtMs, manager, pushStats, useManager } from '../hooks/store';

interface Message {
  role: 'user' | 'model';
  text: string;
  stats?: GenerationStats;
  error?: string;
}

const EXAMPLES = ['ROMEO:\nO, she doth teach the torches to burn bright!', 'KING RICHARD III:\nNow is the winter of our discontent', 'First Citizen:\nWe are accounted poor citizens'];

export function PlaygroundPage() {
  const s = useManager();
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [prompt, setPrompt] = useState(EXAMPLES[0]);
  const [params, setParams] = useState<SamplingParams>(DEFAULT_SAMPLING);
  const [maxTokens, setMaxTokens] = useState(120);
  const [continueConversation, setContinue] = useState(true);
  const [busy, setBusy] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchModelIndex().then(setModels).catch(() => setModels([]));
  }, []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' });
  }, [messages]);

  const ready = s.status === 'ready' && !!s.engine && !!s.tokenizer;

  async function run() {
    if (!ready || busy) return;
    const engine = s.engine!;
    const tok = s.tokenizer!;
    const history = continueConversation ? messages.filter((m) => !m.error).map((m) => m.text).join('') : '';
    const fullPrompt = history + (history && !history.endsWith('\n') ? '\n\n' : '') + prompt;
    const ac = new AbortController();
    abortRef.current = ac;
    setBusy(true);
    setMessages((m) => [...m, { role: 'user', text: (history && !history.endsWith('\n') ? '\n\n' : '') + prompt }, { role: 'model', text: '' }]);
    try {
      const res = await generate(engine, tok, fullPrompt, {
        maxNewTokens: maxTokens,
        sampling: params,
        signal: ac.signal,
        cache: manager.cache,
        deviceTopKLimit: engine instanceof GpuEngine ? engine.options.maxTopK : 0,
        onToken: ({ text }) => setMessages((m) => [...m.slice(0, -1), { ...m[m.length - 1], text: m[m.length - 1].text + text }]),
      });
      setMessages((m) => [...m.slice(0, -1), { role: 'model', text: res.text, stats: res.stats }]);
      const mem = engine.memory();
      pushStats({ ...res.stats, at: new Date().toISOString(), memory: { weights: mem.weightsBytes, activations: mem.activationsBytes, kv: mem.kvCacheBytes, scratch: mem.scratchBytes, total: mem.totalBytes } });
      setPrompt('');
    } catch (e) {
      setMessages((m) => [...m.slice(0, -1), { role: 'model', text: '', error: (e as Error).message }]);
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  }

  async function switchModel(id: string) {
    const m = models.find((x) => x.id === id);
    if (!m) return;
    setMessages([]);
    try {
      await manager.load(await loadModelFromUrl(m.path), s.backend ?? 'webgpu');
    } catch (e) {
      const hint = (m as ModelEntry & { optional?: boolean }).optional ? ' — this model is not bundled; run `npm run import:gpt2` first.' : '';
      setMessages([{ role: 'model', text: '', error: `could not load ${m.name}: ${(e as Error).message}${hint}` }]);
    }
  }

  const set = <K extends keyof SamplingParams>(k: K, v: SamplingParams[K]) => setParams((p) => ({ ...p, [k]: v }));

  return (
    <div className="page">
      <div className="playground">
        <div className="chat">
          <div className="banner info small">
            The bundled model is a 5.3M-parameter GPT trained from scratch on ~1 MB of Shakespeare. It continues text in that style; it is not an
            instruction-following assistant. With “continue conversation” on, the whole transcript is the prompt and the KV cache reuses the shared prefix.
          </div>
          <div className="messages" data-testid="messages">
            {messages.length === 0 && <div className="empty">Write a prompt and press Generate. Try a character name followed by a colon and a newline.</div>}
            {messages.map((m, i) => (
              <div key={i} className={`msg ${m.role}`} data-testid={m.role === 'model' ? 'model-output' : undefined}>
                <div className="role">{m.role === 'user' ? 'Prompt' : 'Model'}</div>
                {m.error ? <span className="status-fail">Error: {m.error}</span> : m.text}
                {m.role === 'model' && busy && i === messages.length - 1 && <span className="cursor" />}
                {m.stats && (
                  <div className="meta" data-testid="gen-stats">
                    <span>{m.stats.generatedTokens} tokens</span>
                    <span>{m.stats.decodeTokensPerSecond.toFixed(1)} tok/s</span>
                    <span>TTFT {fmtMs(m.stats.timeToFirstTokenMs)}</span>
                    <span>prefill {m.stats.prefillTokens} tok{m.stats.reusedTokens ? ` (+${m.stats.reusedTokens} cached)` : ''} in {fmtMs(m.stats.prefillMs)}</span>
                    {m.stats.gpuMs !== undefined && <span>GPU {fmtMs(m.stats.gpuMs)}</span>}
                    <span>readback: {m.stats.readbackMode}</span>
                    <span>stop: {m.stats.stopReason}</span>
                    <span>{s.backend === 'webgpu' ? 'WebGPU' : 'CPU'}</span>
                  </div>
                )}
              </div>
            ))}
            <div ref={endRef} />
          </div>
          <textarea
            data-testid="prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) void run();
            }}
            placeholder="Prompt (Ctrl+Enter to generate)"
          />
          <div className="row">
            <button className="btn primary" disabled={!ready || busy} onClick={() => void run()} data-testid="generate">
              Generate
            </button>
            <button className="btn danger" disabled={!busy} onClick={() => abortRef.current?.abort()} data-testid="stop">
              Stop
            </button>
            <button className="btn" disabled={busy} onClick={() => { setMessages([]); manager.cache.tokens = []; s.engine?.reset(); }} data-testid="clear">
              Clear conversation
            </button>
            <span className="grow" />
            {EXAMPLES.map((e) => (
              <button key={e} className="btn small" onClick={() => setPrompt(e)} disabled={busy}>
                {e.split(':')[0]}
              </button>
            ))}
          </div>
        </div>

        <aside className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14, alignSelf: 'start' }}>
          <h2>Generation settings</h2>
          <div className="field">
            <label>Model</label>
            <select value={s.model?.manifest.name ?? ''} onChange={(e) => void switchModel(e.target.value)} disabled={busy} data-testid="model-select">
              {models.filter((m) => m.kind === 'trained').map((m) => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
              {s.model && !models.some((m) => m.id === s.model!.manifest.name) && <option value={s.model.manifest.name}>{s.model.manifest.name}</option>}
            </select>
          </div>
          <div className="field">
            <label>Temperature <b>{params.temperature.toFixed(2)}{params.temperature === 0 ? ' (greedy)' : ''}</b></label>
            <input type="range" min={0} max={2} step={0.05} value={params.temperature} onChange={(e) => set('temperature', +e.target.value)} data-testid="temperature" />
          </div>
          <div className="field">
            <label>Top-k <b>{params.topK || 'off'}</b></label>
            <input type="range" min={0} max={100} step={1} value={params.topK} onChange={(e) => set('topK', +e.target.value)} />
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
            <label>Max output tokens <b>{maxTokens}</b></label>
            <input type="range" min={1} max={s.model ? s.model.config.contextLength - 1 : 255} step={1} value={maxTokens} onChange={(e) => setMaxTokens(+e.target.value)} data-testid="max-tokens" />
          </div>
          <div className="field">
            <label>Seed</label>
            <input type="number" value={params.seed} onChange={(e) => set('seed', Math.floor(+e.target.value))} />
          </div>
          <label className="row small muted">
            <input type="checkbox" checked={continueConversation} onChange={(e) => setContinue(e.target.checked)} /> continue conversation (KV-cache prefix reuse)
          </label>
          <hr className="sep" />
          <div className="small faint">
            Readback: temperature 0 → GPU argmax (4 B/token); top-k ≤ 64 → GPU top-k; otherwise full logits. Context: {s.model?.config.contextLength ?? '—'} tokens.
          </div>
        </aside>
      </div>
    </div>
  );
}
