/**
 * Token sampling. Applied on the CPU to whatever candidate set the engine
 * returns (full logits, or the GPU-computed top-k candidates).
 *
 * Order of operations (documented in docs/ARCHITECTURE.md):
 *   1. repetition penalty (CTRL style: positive logits divided by p, negative multiplied by p)
 *   2. temperature == 0  -> greedy argmax (ties -> lowest token id)
 *   3. logits / temperature
 *   4. top-k  (keep the k largest)
 *   5. softmax
 *   6. top-p  (smallest prefix of the descending distribution whose mass >= p)
 *   7. sample with a seeded PRNG
 */
export interface SamplingParams {
  temperature: number; // 0 = greedy
  topK: number; // 0 = disabled
  topP: number; // 1 = disabled
  repetitionPenalty: number; // 1 = disabled
  seed: number;
}

export const DEFAULT_SAMPLING: SamplingParams = { temperature: 0.8, topK: 40, topP: 0.95, repetitionPenalty: 1.1, seed: 42 };

/** mulberry32: small, fast, deterministic 32-bit PRNG. */
export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function penalize(v: number, p: number): number {
  return v > 0 ? v / p : v * p;
}

export interface Candidates {
  ids: Int32Array | number[];
  logits: Float32Array | number[];
}

/** Choose a token from candidates. `penaltyTokens` are applied unless `alreadyPenalized`. */
export function sampleFromCandidates(
  cand: Candidates,
  params: SamplingParams,
  rng: () => number,
  penaltyTokens: Set<number> = new Set(),
  alreadyPenalized = false,
): number {
  const n = cand.ids.length;
  if (n === 0) throw new Error('no candidates to sample from');
  const ids = Array.from(cand.ids);
  const lg = Float64Array.from(cand.logits as ArrayLike<number>);
  if (!alreadyPenalized && params.repetitionPenalty !== 1) {
    for (let i = 0; i < n; i++) if (penaltyTokens.has(ids[i])) lg[i] = penalize(lg[i], params.repetitionPenalty);
  }
  let order = Array.from({ length: n }, (_, i) => i).sort((a, b) => lg[b] - lg[a] || ids[a] - ids[b]);
  if (params.temperature <= 0) return ids[order[0]];
  if (params.topK > 0 && params.topK < order.length) order = order.slice(0, params.topK);
  const maxL = lg[order[0]] / params.temperature;
  const probs = order.map((i) => Math.exp(lg[i] / params.temperature - maxL));
  const total = probs.reduce((s, p) => s + p, 0);
  for (let i = 0; i < probs.length; i++) probs[i] /= total;
  let keep = probs.length;
  if (params.topP < 1) {
    let cum = 0;
    for (let i = 0; i < probs.length; i++) {
      cum += probs[i];
      if (cum >= params.topP) {
        keep = i + 1;
        break;
      }
    }
  }
  const mass = probs.slice(0, keep).reduce((s, p) => s + p, 0);
  let r = rng() * mass;
  for (let i = 0; i < keep; i++) {
    r -= probs[i];
    if (r <= 0) return ids[order[i]];
  }
  return ids[order[keep - 1]];
}

export function sampleFromLogits(logits: Float32Array, params: SamplingParams, rng: () => number, penaltyTokens?: Set<number>): number {
  const ids = new Int32Array(logits.length);
  for (let i = 0; i < ids.length; i++) ids[i] = i;
  return sampleFromCandidates({ ids, logits }, params, rng, penaltyTokens);
}
