/**
 * Interpretability probes, computed with the CPU reference engine (whose
 * logits match the GPU engine within ~2e-6 and NumPy within ~2e-4).
 *
 *   attention maps   softmax(q kᵀ/√d + mask) for every layer and head
 *   logit lens       ln_f + tied LM head applied to the residual stream after
 *                    each layer: "what would the model predict if it stopped here?"
 */
import type { LoadedModel } from '../../core/model/modelFormat';
import { CpuEngine, type ForwardCapture } from './cpuEngine';

export interface LensEntry {
  layer: number; // 0 = embeddings, L = final
  top: { id: number; prob: number }[];
  /** Probability assigned to the actual next token (if known). */
  targetProb?: number;
  targetRank?: number;
}

export interface Analysis {
  tokens: number[];
  nLayers: number;
  nHeads: number;
  attn: Float32Array[][]; // [layer][head] T x T
  resid: Float32Array[]; // [L+1] T x D
  engine: CpuEngine;
  ms: number;
}

export function analyze(model: LoadedModel, tokens: number[]): Analysis {
  const t0 = performance.now();
  const engine = new CpuEngine(model);
  const capture: ForwardCapture = { attn: [], resid: [] };
  engine.forwardHidden(tokens, capture);
  return { tokens, nLayers: model.config.nLayers, nHeads: model.config.nHeads, attn: capture.attn!, resid: capture.resid!, engine, ms: performance.now() - t0 };
}

/** Logit lens at sequence position `pos` (predicting token pos+1). */
export function logitLens(a: Analysis, pos: number, topN = 5): LensEntry[] {
  const D = a.engine.config.dModel;
  const target = a.tokens[pos + 1];
  return a.resid.map((r, layer) => {
    const logits = a.engine.unembed(r.subarray(pos * D, (pos + 1) * D), 1);
    let m = -Infinity;
    for (let i = 0; i < logits.length; i++) m = Math.max(m, logits[i]);
    let z = 0;
    for (let i = 0; i < logits.length; i++) z += Math.exp(logits[i] - m);
    const prob = (i: number) => Math.exp(logits[i] - m) / z;
    const order = Array.from(logits.keys()).sort((x, y) => logits[y] - logits[x]);
    const entry: LensEntry = { layer, top: order.slice(0, topN).map((id) => ({ id, prob: prob(id) })) };
    if (target !== undefined) {
      entry.targetProb = prob(target);
      entry.targetRank = order.indexOf(target) + 1;
    }
    return entry;
  });
}

/** Mean over heads of a layer's attention (or a single head). */
export function attentionMatrix(a: Analysis, layer: number, head: number | 'mean'): Float32Array {
  if (head !== 'mean') return a.attn[layer][head];
  const T = a.tokens.length;
  const out = new Float32Array(T * T);
  for (const h of a.attn[layer]) for (let i = 0; i < out.length; i++) out[i] += h[i] / a.nHeads;
  return out;
}
