/**
 * Common interface implemented by the WebGPU engine (src/gpu/model/gpuEngine.ts)
 * and the CPU fallback engine (src/cpu/reference/cpuEngine.ts).
 */
import type { ModelConfig } from './config/modelConfig';

export type BackendKind = 'webgpu' | 'cpu';

/** What the engine should return after a forward pass. */
export type Readback =
  | { kind: 'logits' } // full last-position logits (V floats)
  | { kind: 'argmax'; penaltyTokens?: number[]; penalty?: number } // 1 token id
  | { kind: 'topk'; k: number; penaltyTokens?: number[]; penalty?: number }; // k (id, logit) pairs, descending

export interface ForwardTimings {
  /** Wall-clock time of the whole call (encode + submit + GPU + readback), ms. */
  wallMs: number;
  /** GPU execution time from timestamp queries, ms (undefined if unavailable / CPU). */
  gpuMs?: number;
  /** Time spent awaiting the readback mapAsync after submit, ms (GPU only). */
  readbackMs?: number;
  /** CPU time to encode + submit the commands, ms (GPU only). */
  encodeMs?: number;
}

export interface ForwardResult {
  logits?: Float32Array;
  argmax?: number;
  topk?: { ids: Int32Array; logits: Float32Array };
  timings: ForwardTimings;
}

export interface MemoryReport {
  weightsBytes: number;
  activationsBytes: number;
  kvCacheBytes: number;
  scratchBytes: number;
  totalBytes: number;
  budgetBytes?: number;
}

export interface InferenceEngine {
  readonly backend: BackendKind;
  readonly config: ModelConfig;
  readonly description: string;
  /** Number of positions currently held in the KV cache. */
  readonly position: number;
  /** Append `tokens` at the current position (prefill if many, decode if one) and run the model. */
  forward(tokens: number[], readback: Readback): Promise<ForwardResult>;
  /** Clear the KV cache. */
  reset(): void;
  memory(): MemoryReport;
  dispose(): void;
}

export class ContextOverflowError extends Error {}

export function checkTokens(config: ModelConfig, position: number, tokens: number[]): void {
  if (tokens.length === 0) throw new Error('forward() called with no tokens');
  if (position + tokens.length > config.contextLength) {
    throw new ContextOverflowError(`sequence of ${position + tokens.length} tokens exceeds context length ${config.contextLength}`);
  }
  for (const t of tokens) {
    if (!Number.isInteger(t) || t < 0 || t >= config.vocabSize) throw new Error(`token id ${t} out of range [0, ${config.vocabSize})`);
  }
}
