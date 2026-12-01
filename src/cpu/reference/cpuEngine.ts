/**
 * CPU inference engine (pure TypeScript). Serves as
 *   - the fallback when WebGPU is unavailable (clearly labelled "CPU" in the UI), and
 *   - an in-browser reference for GPU end-to-end tests.
 *
 * KV cache layout per layer: K[h][pos][d], V[h][pos][d] (float32).
 */
import { headDim, kvCacheBytes, type ModelConfig } from '../../core/config/modelConfig';
import { checkTokens, type ForwardResult, type InferenceEngine, type MemoryReport, type Readback } from '../../core/engine';
import type { LoadedModel } from '../../core/model/modelFormat';
import { penalize } from '../../core/generation/sampling';
import * as ops from './ops';

interface LayerWeights {
  ln1g: Float32Array; ln1b: Float32Array;
  wqkv: Float32Array; bqkv: Float32Array;
  wo: Float32Array; bo: Float32Array;
  ln2g: Float32Array; ln2b: Float32Array;
  wfc: Float32Array; bfc: Float32Array;
  wproj: Float32Array; bproj: Float32Array;
}

/**
 * Optional capture of internals during a forward pass (interpretability probes).
 * attn[layer][head]: probabilities [T, pos0+T] (row = query, col = key).
 * resid: residual stream [T, D] after the embedding (index 0) and after each layer.
 */
export interface ForwardCapture {
  attn?: Float32Array[][];
  resid?: Float32Array[];
}

export class CpuEngine implements InferenceEngine {
  readonly backend = 'cpu' as const;
  readonly config: ModelConfig;
  readonly description = 'CPU reference (TypeScript, float32 storage / float64 accumulation)';
  private readonly wte: Float32Array;
  private readonly wpe: Float32Array;
  private readonly lnfG: Float32Array;
  private readonly lnfB: Float32Array;
  private readonly layers: LayerWeights[] = [];
  private readonly kCache: Float32Array[] = [];
  private readonly vCache: Float32Array[] = [];
  private pos = 0;
  private weightsBytes = 0;

  constructor(model: LoadedModel) {
    this.config = model.config;
    const t = (n: string) => {
      const a = model.tensorF32(n);
      this.weightsBytes += a.byteLength;
      return a;
    };
    this.wte = t('wte');
    this.wpe = t('wpe');
    for (let i = 0; i < this.config.nLayers; i++) {
      const p = `h.${i}.`;
      this.layers.push({
        ln1g: t(p + 'ln_1.weight'), ln1b: t(p + 'ln_1.bias'),
        wqkv: t(p + 'attn.c_attn.weight'), bqkv: t(p + 'attn.c_attn.bias'),
        wo: t(p + 'attn.c_proj.weight'), bo: t(p + 'attn.c_proj.bias'),
        ln2g: t(p + 'ln_2.weight'), ln2b: t(p + 'ln_2.bias'),
        wfc: t(p + 'mlp.c_fc.weight'), bfc: t(p + 'mlp.c_fc.bias'),
        wproj: t(p + 'mlp.c_proj.weight'), bproj: t(p + 'mlp.c_proj.bias'),
      });
      const n = this.config.nHeads * this.config.contextLength * headDim(this.config);
      this.kCache.push(new Float32Array(n));
      this.vCache.push(new Float32Array(n));
    }
    this.lnfG = t('ln_f.weight');
    this.lnfB = t('ln_f.bias');
  }

  get position(): number {
    return this.pos;
  }

  reset(): void {
    this.pos = 0;
  }

  /** Hidden states after ln_f for all new rows: [T, D]. Exposed for tests and interpretability probes. */
  forwardHidden(tokens: number[], capture?: ForwardCapture): Float32Array {
    checkTokens(this.config, this.pos, tokens);
    const { dModel: D, nHeads: H, dFF: F, layerNormEps: eps, contextLength: ctx } = this.config;
    const hd = headDim(this.config);
    const T = tokens.length;
    const pos0 = this.pos;
    const x = new Float32Array(T * D);
    for (let i = 0; i < T; i++) {
      for (let d = 0; d < D; d++) x[i * D + d] = this.wte[tokens[i] * D + d] + this.wpe[(pos0 + i) * D + d];
    }
    const h = new Float32Array(T * D);
    const qkv = new Float32Array(T * 3 * D);
    const att = new Float32Array(T * D);
    const proj = new Float32Array(T * D);
    const ff = new Float32Array(T * F);
    const qh = new Float32Array(T * hd);
    const oh = new Float32Array(T * hd);
    capture?.resid?.push(x.slice());
    this.layers.forEach((L, li) => {
      ops.layerNorm(x, L.ln1g, L.ln1b, T, D, eps, h);
      ops.addBias(ops.matmul(h, L.wqkv, T, D, 3 * D, false, qkv), L.bqkv, T, 3 * D);
      const kc = this.kCache[li];
      const vc = this.vCache[li];
      for (let i = 0; i < T; i++) {
        for (let hh = 0; hh < H; hh++) {
          for (let d = 0; d < hd; d++) {
            const dst = (hh * ctx + pos0 + i) * hd + d;
            kc[dst] = qkv[i * 3 * D + D + hh * hd + d];
            vc[dst] = qkv[i * 3 * D + 2 * D + hh * hd + d];
          }
        }
      }
      for (let hh = 0; hh < H; hh++) {
        for (let i = 0; i < T; i++) for (let d = 0; d < hd; d++) qh[i * hd + d] = qkv[i * 3 * D + hh * hd + d];
        const keys = kc.subarray(hh * ctx * hd, (hh * ctx + pos0 + T) * hd);
        const vals = vc.subarray(hh * ctx * hd, (hh * ctx + pos0 + T) * hd);
        let probs: { data: Float32Array; stride: number; rowOffset: number } | undefined;
        if (capture?.attn) {
          const data = new Float32Array(T * (pos0 + T));
          capture.attn[li] ??= [];
          capture.attn[li][hh] = data;
          probs = { data, stride: pos0 + T, rowOffset: 0 };
        }
        ops.attentionHead(qh, keys, vals, T, hd, pos0, oh, probs);
        for (let i = 0; i < T; i++) for (let d = 0; d < hd; d++) att[i * D + hh * hd + d] = oh[i * hd + d];
      }
      ops.addBias(ops.matmul(att, L.wo, T, D, D, false, proj), L.bo, T, D);
      ops.add(x, proj, x);
      ops.layerNorm(x, L.ln2g, L.ln2b, T, D, eps, h);
      ops.gelu(ops.addBias(ops.matmul(h, L.wfc, T, D, F, false, ff), L.bfc, T, F), ff);
      ops.addBias(ops.matmul(ff, L.wproj, T, F, D, false, proj), L.bproj, T, D);
      ops.add(x, proj, x);
      capture?.resid?.push(x.slice());
    });
    this.pos = pos0 + T;
    return ops.layerNorm(x, this.lnfG, this.lnfB, T, D, eps);
  }

  /** LayerNorm(ln_f) + tied LM head on arbitrary hidden rows [rows, D] -> logits [rows, V] (logit lens). */
  unembed(hidden: Float32Array, rows: number): Float32Array {
    const { dModel: D, vocabSize: V, layerNormEps: eps } = this.config;
    const h = ops.layerNorm(hidden, this.lnfG, this.lnfB, rows, D, eps);
    return ops.matmul(h, this.wte, rows, D, V, true);
  }

  /** Logits for all new rows [T, V]. Exposed for tests. */
  forwardAllLogits(tokens: number[]): Float32Array {
    const hidden = this.forwardHidden(tokens);
    return ops.matmul(hidden, this.wte, tokens.length, this.config.dModel, this.config.vocabSize, true);
  }

  async forward(tokens: number[], readback: Readback): Promise<ForwardResult> {
    const t0 = performance.now();
    const hidden = this.forwardHidden(tokens);
    const D = this.config.dModel;
    const last = hidden.subarray((tokens.length - 1) * D, tokens.length * D);
    const logits = ops.matmul(last, this.wte, 1, D, this.config.vocabSize, true);
    const result: ForwardResult = { timings: { wallMs: 0 } };
    if (readback.kind === 'logits') {
      result.logits = logits;
    } else {
      if (readback.penalty !== undefined && readback.penalty !== 1) {
        for (const id of new Set(readback.penaltyTokens ?? [])) logits[id] = penalize(logits[id], readback.penalty);
      }
      if (readback.kind === 'argmax') result.argmax = ops.argmax(logits);
      else {
        const ids = ops.topK(logits, Math.min(readback.k, logits.length));
        result.topk = { ids, logits: Float32Array.from(ids, (i) => logits[i]) };
      }
    }
    result.timings.wallMs = performance.now() - t0;
    return result;
  }

  memory(): MemoryReport {
    const kv = kvCacheBytes(this.config);
    return { weightsBytes: this.weightsBytes, activationsBytes: 0, kvCacheBytes: kv, scratchBytes: 0, totalBytes: this.weightsBytes + kv };
  }

  dispose(): void {
    this.pos = 0;
  }
}
