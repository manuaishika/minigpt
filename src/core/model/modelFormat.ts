/**
 * IRIS-GPT model format (see docs/MODEL_FORMAT.md).
 *
 *   model.json      manifest: config, tensor index (name/shape/dtype/offset/byteLength)
 *   weights.bin     little-endian tensor data, each tensor 256-byte aligned
 *   tokenizer.json  byte-level BPE tokenizer
 *
 * Every manifest is validated against the canonical tensor list for its config:
 * missing, unexpected or mis-shaped tensors are a hard error. The loader never
 * substitutes random weights.
 */
import { ModelConfig, parameterCount, validateConfig } from '../config/modelConfig';

export type WeightDType = 'f32' | 'f16';

export interface TensorInfo {
  name: string;
  shape: number[];
  dtype: WeightDType;
  offset: number;
  byteLength: number;
}

export interface ModelManifest {
  format: 'iris-gpt';
  formatVersion: 1;
  architecture: 'gpt2';
  name: string;
  description?: string;
  config: ModelConfig;
  parameterCount: number;
  weights: { file: string; byteLength: number; sha256?: string; alignment: number };
  tokenizer: { file: string; type: 'iris-bpe' } | null;
  tensors: TensorInfo[];
  conversion?: Record<string, unknown>;
  provenance?: Record<string, unknown>;
}

export class ModelFormatError extends Error {}

/** Canonical tensor names and shapes, in file order (mirrors numpy_gpt.tensor_shapes). */
export function expectedTensors(c: ModelConfig): Map<string, number[]> {
  const D = c.dModel;
  const F = c.dFF;
  const m = new Map<string, number[]>([
    ['wte', [c.vocabSize, D]],
    ['wpe', [c.contextLength, D]],
  ]);
  for (let i = 0; i < c.nLayers; i++) {
    const p = `h.${i}.`;
    m.set(p + 'ln_1.weight', [D]).set(p + 'ln_1.bias', [D]);
    m.set(p + 'attn.c_attn.weight', [D, 3 * D]).set(p + 'attn.c_attn.bias', [3 * D]);
    m.set(p + 'attn.c_proj.weight', [D, D]).set(p + 'attn.c_proj.bias', [D]);
    m.set(p + 'ln_2.weight', [D]).set(p + 'ln_2.bias', [D]);
    m.set(p + 'mlp.c_fc.weight', [D, F]).set(p + 'mlp.c_fc.bias', [F]);
    m.set(p + 'mlp.c_proj.weight', [F, D]).set(p + 'mlp.c_proj.bias', [D]);
  }
  m.set('ln_f.weight', [D]).set('ln_f.bias', [D]);
  return m;
}

const DTYPE_BYTES: Record<WeightDType, number> = { f32: 4, f16: 2 };

export function parseManifest(raw: unknown): ModelManifest {
  if (typeof raw !== 'object' || raw === null) throw new ModelFormatError('model.json must be an object');
  const o = raw as Record<string, unknown>;
  if (o.format !== 'iris-gpt') throw new ModelFormatError(`not an iris-gpt model (format=${String(o.format)})`);
  if (o.formatVersion !== 1) throw new ModelFormatError(`unsupported formatVersion ${String(o.formatVersion)}`);
  if (o.architecture !== 'gpt2') throw new ModelFormatError(`unsupported architecture ${String(o.architecture)}`);
  let config: ModelConfig;
  try {
    config = validateConfig(o.config);
  } catch (e) {
    throw new ModelFormatError(`invalid config: ${(e as Error).message}`);
  }
  const weights = o.weights as ModelManifest['weights'] | undefined;
  if (!weights || typeof weights.file !== 'string' || typeof weights.byteLength !== 'number') {
    throw new ModelFormatError('manifest.weights is missing or invalid');
  }
  if (!Array.isArray(o.tensors)) throw new ModelFormatError('manifest.tensors must be an array');
  const tensors = o.tensors as TensorInfo[];

  const expected = expectedTensors(config);
  const seen = new Set<string>();
  const problems: string[] = [];
  for (const t of tensors) {
    if (seen.has(t.name)) problems.push(`duplicate tensor ${t.name}`);
    seen.add(t.name);
    const shape = expected.get(t.name);
    if (!shape) {
      problems.push(`unexpected tensor ${t.name}`);
      continue;
    }
    if (t.shape.length !== shape.length || t.shape.some((v, i) => v !== shape[i])) {
      problems.push(`tensor ${t.name} has shape [${t.shape}] expected [${shape}]`);
    }
    if (t.dtype !== 'f32' && t.dtype !== 'f16') problems.push(`tensor ${t.name} has unsupported dtype ${String(t.dtype)}`);
    const n = shape.reduce((a, b) => a * b, 1);
    if (t.byteLength !== n * (DTYPE_BYTES[t.dtype] ?? 0)) problems.push(`tensor ${t.name} byteLength ${t.byteLength} inconsistent with shape/dtype`);
    if (t.offset < 0 || t.offset + t.byteLength > weights.byteLength) problems.push(`tensor ${t.name} lies outside weights file`);
    if (t.offset % 4 !== 0) problems.push(`tensor ${t.name} offset not 4-byte aligned`);
  }
  for (const name of expected.keys()) if (!seen.has(name)) problems.push(`missing tensor ${name}`);
  const pc = parameterCount(config);
  if (typeof o.parameterCount === 'number' && o.parameterCount !== pc) problems.push(`parameterCount ${o.parameterCount} != ${pc} computed from config`);
  if (problems.length) throw new ModelFormatError(`invalid model manifest:\n  ${problems.join('\n  ')}`);

  return { ...(o as unknown as ModelManifest), config, parameterCount: pc };
}

/** IEEE 754 half -> float (bit-exact, handles subnormals/inf/nan). */
export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

const HALF_TABLE = (() => {
  const t = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) t[i] = halfToFloat(i);
  return t;
})();

/** float -> IEEE half bits, round-to-nearest-even. */
const F32_SCRATCH = new Float32Array(1);
const U32_SCRATCH = new Uint32Array(F32_SCRATCH.buffer);
export function floatToHalf(v: number): number {
  F32_SCRATCH[0] = v;
  const x = U32_SCRATCH[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    const half = 1 << (shift - 1);
    let r = mant >> shift;
    const rem = mant & ((1 << shift) - 1);
    if (rem > half || (rem === half && r & 1)) r++;
    return sign | r;
  }
  let r = mant >> 13;
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && r & 1)) {
    r++;
    if (r === 0x400) {
      r = 0;
      e++;
      if (e >= 31) return sign | 0x7c00;
    }
  }
  return sign | (e << 10) | r;
}

/** A loaded model: manifest + raw weight bytes (kept for CPU fallback and GPU re-upload after device loss). */
export class LoadedModel {
  constructor(
    readonly manifest: ModelManifest,
    readonly weightBytes: ArrayBuffer,
    readonly tokenizerJson: unknown | null,
  ) {
    if (weightBytes.byteLength !== manifest.weights.byteLength) {
      throw new ModelFormatError(`weights.bin is ${weightBytes.byteLength} bytes, manifest says ${manifest.weights.byteLength}`);
    }
  }

  get config(): ModelConfig {
    return this.manifest.config;
  }

  tensorInfo(name: string): TensorInfo {
    const t = this.manifest.tensors.find((x) => x.name === name);
    if (!t) throw new ModelFormatError(`tensor ${name} not found`);
    return t;
  }

  /** Raw bytes of a tensor as stored in the file (f32 or f16 bits). */
  rawTensor(name: string): { dtype: WeightDType; bytes: Uint8Array } {
    const t = this.tensorInfo(name);
    return { dtype: t.dtype, bytes: new Uint8Array(this.weightBytes, t.offset, t.byteLength) };
  }

  /** Tensor decoded to float32 (copy). */
  tensorF32(name: string): Float32Array {
    const t = this.tensorInfo(name);
    if (t.dtype === 'f32') return new Float32Array(this.weightBytes.slice(t.offset, t.offset + t.byteLength));
    const h = new Uint16Array(this.weightBytes, t.offset, t.byteLength / 2);
    const out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) out[i] = HALF_TABLE[h[i]];
    return out;
  }

  get storedDType(): WeightDType {
    return this.manifest.tensors[0].dtype;
  }
}

export interface LoadProgress {
  phase: 'manifest' | 'weights' | 'tokenizer' | 'done';
  loaded: number;
  total: number;
}

async function fetchChecked(url: string, signal?: AbortSignal): Promise<Response> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new ModelFormatError(`failed to fetch ${url}: HTTP ${r.status}`);
  return r;
}

async function readWithProgress(r: Response, total: number, onProgress?: (p: LoadProgress) => void): Promise<ArrayBuffer> {
  if (!r.body || !onProgress) return r.arrayBuffer();
  const reader = r.body.getReader();
  const out = new Uint8Array(total);
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > total) throw new ModelFormatError('weights.bin larger than manifest byteLength');
    out.set(value, loaded);
    loaded += value.length;
    onProgress({ phase: 'weights', loaded, total });
  }
  if (loaded !== total) throw new ModelFormatError(`weights.bin truncated: ${loaded} of ${total} bytes`);
  return out.buffer;
}

/** Load a model directory served over HTTP (e.g. /models/tiny-shakespeare/). */
export async function loadModelFromUrl(baseUrl: string, onProgress?: (p: LoadProgress) => void, signal?: AbortSignal): Promise<LoadedModel> {
  const base = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
  onProgress?.({ phase: 'manifest', loaded: 0, total: 1 });
  const manifest = parseManifest(await (await fetchChecked(base + 'model.json', signal)).json());
  const weights = await readWithProgress(await fetchChecked(base + manifest.weights.file, signal), manifest.weights.byteLength, onProgress);
  let tok: unknown = null;
  if (manifest.tokenizer) {
    onProgress?.({ phase: 'tokenizer', loaded: 0, total: 1 });
    tok = await (await fetchChecked(base + manifest.tokenizer.file, signal)).json();
  }
  onProgress?.({ phase: 'done', loaded: 1, total: 1 });
  return new LoadedModel(manifest, weights, tok);
}

/** Load from user-selected files (model.json + weights.bin + tokenizer.json). */
export async function loadModelFromFiles(files: File[]): Promise<LoadedModel> {
  const byName = new Map(files.map((f) => [f.name, f]));
  const mf = byName.get('model.json');
  if (!mf) throw new ModelFormatError('model.json not among selected files');
  const manifest = parseManifest(JSON.parse(await mf.text()));
  const wf = byName.get(manifest.weights.file);
  if (!wf) throw new ModelFormatError(`${manifest.weights.file} not among selected files`);
  let tok: unknown = null;
  if (manifest.tokenizer) {
    const tf = byName.get(manifest.tokenizer.file);
    if (!tf) throw new ModelFormatError(`${manifest.tokenizer.file} not among selected files`);
    tok = JSON.parse(await tf.text());
  }
  return new LoadedModel(manifest, await wf.arrayBuffer(), tok);
}

/** Convert a Float32Array to IEEE half bits (round-to-nearest-even). */
export function f32ToHalfArray(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = floatToHalf(src[i]);
  return out;
}
