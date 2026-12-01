/**
 * Autoregressive generation loop shared by both backends.
 *
 * Readback policy (keeps GPU->CPU traffic minimal):
 *   temperature == 0                  -> GPU argmax       (4 bytes per token)
 *   1 <= topK <= engine max (64)      -> GPU top-k        (8*k bytes per token)
 *   otherwise (top-k off / too large) -> full logits      (4*V bytes per token)
 * The repetition penalty is applied on the GPU before argmax/top-k, or on the
 * CPU for full-logit readback. Final temperature / top-p sampling happens on the CPU.
 *
 * KV-cache reuse: if `cache.tokens` (what the engine currently holds) is a
 * strict prefix of the new prompt, only the new suffix is prefilled. This is
 * what makes multi-turn chat cheap. Otherwise the cache is reset.
 */
import { ContextOverflowError, type InferenceEngine, type Readback } from '../engine';
import type { ByteBPETokenizer } from '../tokenizer/bpe';
import { type SamplingParams, createRng, sampleFromCandidates, sampleFromLogits } from './sampling';

export interface GenerateOptions {
  maxNewTokens: number;
  sampling: SamplingParams;
  /** Token ids that end generation (default: tokenizer EOS). */
  stopTokens?: number[];
  /** Strings that end generation (checked on decoded output). */
  stopStrings?: string[];
  signal?: AbortSignal;
  onToken?: (e: TokenEvent) => void;
  /**
   * If > 0, report the top-N candidates for every generated token. In greedy
   * mode this switches the GPU readback from argmax to top-N (the first
   * candidate is the argmax with identical tie-breaking), so the token choice
   * is unchanged.
   */
  captureCandidates?: number;
  /** Mutable record of the tokens currently in the engine's KV cache. */
  cache?: { tokens: number[] };
  /** Max top-k the engine can do on-device (GpuEngine.options.maxTopK). */
  deviceTopKLimit?: number;
}

export interface TokenCandidate {
  id: number;
  /** Probability at the sampling temperature (T=1 for greedy). Renormalised over the candidate set unless `exact`. */
  prob: number;
  logit: number;
}

export interface TokenEvent {
  id: number;
  text: string;
  index: number;
  /** Absolute position of the token in the sequence. */
  position: number;
  candidates?: TokenCandidate[];
  /** Probability of the chosen token (same normalisation as candidates). */
  prob?: number;
  /** Entropy (nats) of the candidate distribution. */
  entropy?: number;
  /** True when probabilities come from the full vocabulary softmax, false when renormalised over top-k. */
  exact?: boolean;
  wallMs: number;
  gpuMs?: number;
}

/** Softmax over candidate logits at temperature t; returns probs and entropy. */
export function candidateDistribution(logits: ArrayLike<number>, t: number): { probs: number[]; entropy: number } {
  const temp = t > 0 ? t : 1;
  let m = -Infinity;
  for (let i = 0; i < logits.length; i++) m = Math.max(m, logits[i] / temp);
  const e = Array.from(logits, (l) => Math.exp(l / temp - m));
  const z = e.reduce((a, b) => a + b, 0);
  const probs = e.map((x) => x / z);
  const entropy = -probs.reduce((a, p) => a + (p > 0 ? p * Math.log(p) : 0), 0);
  return { probs, entropy };
}

export type StopReason = 'length' | 'stop-token' | 'stop-string' | 'cancelled' | 'context';

export interface GenerationStats {
  backend: string;
  promptTokens: number;
  reusedTokens: number;
  prefillTokens: number;
  generatedTokens: number;
  prefillMs: number;
  timeToFirstTokenMs: number;
  decodeMs: number;
  decodeTokensPerSecond: number;
  totalMs: number;
  gpuMs?: number;
  readbackMode: Readback['kind'];
  stopReason: StopReason;
  truncatedPrompt: boolean;
}

export interface GenerationResult {
  text: string;
  tokens: number[];
  stats: GenerationStats;
}

export class GenerationCancelled extends Error {}

const yieldToEventLoop = () => new Promise<void>((r) => setTimeout(r, 0));

export async function generate(engine: InferenceEngine, tok: ByteBPETokenizer, prompt: string | number[], opts: GenerateOptions): Promise<GenerationResult> {
  const t0 = performance.now();
  const ctx = engine.config.contextLength;
  let promptIds = typeof prompt === 'string' ? tok.encode(prompt) : [...prompt];
  if (promptIds.length === 0) {
    if (tok.eosTokenId === null) throw new Error('empty prompt and tokenizer has no EOS token to start from');
    promptIds = [tok.eosTokenId]; // GPT-2 convention: <|endoftext|> as the start-of-document token
  }
  let truncated = false;
  const maxPrompt = Math.max(1, ctx - Math.max(1, Math.min(opts.maxNewTokens, ctx - 1)));
  if (promptIds.length > maxPrompt) {
    promptIds = promptIds.slice(promptIds.length - maxPrompt);
    truncated = true;
  }

  // KV-cache prefix reuse
  const cached = opts.cache?.tokens ?? [];
  let reuse = 0;
  if (!truncated && engine.position === cached.length && cached.length > 0 && cached.length < promptIds.length && cached.every((t, i) => t === promptIds[i])) {
    reuse = cached.length;
  } else {
    engine.reset();
  }
  if (opts.cache) opts.cache.tokens = promptIds.slice(0, reuse);

  const s = opts.sampling;
  const limit = opts.deviceTopKLimit ?? 64;
  const stopTokens = new Set(opts.stopTokens ?? (tok.eosTokenId !== null ? [tok.eosTokenId] : []));
  const rng = createRng(s.seed);
  const seen = new Set(promptIds);
  const mode: Readback['kind'] = s.temperature <= 0 ? 'argmax' : s.topK >= 1 && s.topK <= limit ? 'topk' : 'logits';
  const capture = Math.min(opts.captureCandidates ?? 0, Math.max(1, limit), engine.config.vocabSize);
  const greedyTopK = mode === 'argmax' && capture > 0;
  const readback = (): Readback => {
    const penalty = s.repetitionPenalty !== 1 ? { penalty: s.repetitionPenalty, penaltyTokens: [...seen] } : {};
    if (greedyTopK) return { kind: 'topk', k: capture, ...penalty };
    return mode === 'argmax' ? { kind: 'argmax', ...penalty } : mode === 'topk' ? { kind: 'topk', k: s.topK, ...penalty } : { kind: 'logits' };
  };

  const out: number[] = [];
  const dec = tok.createStreamDecoder();
  let text = '';
  let feed = promptIds.slice(reuse);
  let prefillMs = 0;
  let ttft = 0;
  let gpuMs: number | undefined;
  let stopReason: StopReason = 'length';
  const tDecodeStart = { v: 0 };

  for (let i = 0; i < opts.maxNewTokens; i++) {
    if (opts.signal?.aborted) {
      stopReason = 'cancelled';
      break;
    }
    if (engine.position + feed.length > ctx) {
      stopReason = 'context';
      break;
    }
    let r;
    try {
      r = await engine.forward(feed, readback());
    } catch (e) {
      if (e instanceof ContextOverflowError) {
        stopReason = 'context';
        break;
      }
      throw e;
    }
    if (opts.cache) opts.cache.tokens.push(...feed);
    if (r.timings.gpuMs !== undefined) gpuMs = (gpuMs ?? 0) + r.timings.gpuMs;
    let next: number;
    if (r.argmax !== undefined) next = r.argmax;
    else if (greedyTopK && r.topk) next = r.topk.ids[0];
    else if (r.topk) next = sampleFromCandidates({ ids: r.topk.ids, logits: r.topk.logits }, s, rng, seen, true);
    else next = sampleFromLogits(r.logits!, s, rng, s.repetitionPenalty !== 1 ? seen : undefined);
    if (i === 0) {
      prefillMs = r.timings.wallMs;
      ttft = performance.now() - t0;
      tDecodeStart.v = performance.now();
    }
    if (stopTokens.has(next)) {
      stopReason = 'stop-token';
      break;
    }
    out.push(next);
    seen.add(next);
    const piece = dec.push(next);
    text += piece;
    const ev: TokenEvent = { id: next, text: piece, index: i, position: engine.position, wallMs: r.timings.wallMs, gpuMs: r.timings.gpuMs };
    if (capture > 0) {
      let ids: number[];
      let lg: number[];
      let exact = false;
      if (r.topk) {
        ids = Array.from(r.topk.ids);
        lg = Array.from(r.topk.logits);
      } else if (r.logits) {
        const order = Array.from(r.logits.keys()).sort((a, b) => r.logits![b] - r.logits![a]).slice(0, capture);
        ids = order;
        lg = order.map((k) => r.logits![k]);
        const full = candidateDistribution(r.logits, s.temperature);
        exact = true;
        ev.entropy = full.entropy;
        ev.candidates = ids.map((id, k) => ({ id, logit: lg[k], prob: full.probs[id] }));
        ev.prob = full.probs[next];
      } else {
        ids = [next];
        lg = [0];
      }
      if (!exact) {
        const d = candidateDistribution(lg, s.temperature);
        ev.entropy = d.entropy;
        ev.candidates = ids.slice(0, capture).map((id, k) => ({ id, logit: lg[k], prob: d.probs[k] }));
        const j = ids.indexOf(next);
        ev.prob = j >= 0 ? d.probs[j] : undefined;
      }
      ev.exact = exact;
    }
    opts.onToken?.(ev);
    if (opts.stopStrings?.some((ss) => ss && text.includes(ss))) {
      stopReason = 'stop-string';
      break;
    }
    feed = [next];
    if (engine.backend === 'cpu') await yieldToEventLoop(); // keep the UI responsive on CPU
  }
  text += dec.flush();
  const end = performance.now();
  const decodeTokens = Math.max(0, out.length - 1);
  const decodeMs = tDecodeStart.v ? end - tDecodeStart.v : 0;
  return {
    text,
    tokens: out,
    stats: {
      backend: engine.description,
      promptTokens: promptIds.length,
      reusedTokens: reuse,
      prefillTokens: promptIds.length - reuse,
      generatedTokens: out.length,
      prefillMs,
      timeToFirstTokenMs: ttft,
      decodeMs,
      decodeTokensPerSecond: decodeMs > 0 ? (decodeTokens / decodeMs) * 1000 : 0,
      totalMs: end - t0,
      gpuMs,
      readbackMode: mode,
      stopReason,
      truncatedPrompt: truncated,
    },
  };
}
