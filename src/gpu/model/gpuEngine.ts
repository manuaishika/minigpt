/**
 * WebGPU inference engine.
 *
 * All weights, activations and the KV cache live in GPU buffers. A forward
 * pass (prefill of N tokens or decode of 1 token) is a single command buffer:
 * the host writes the token ids and a 16-byte Step uniform, records the
 * pre-built dispatch list into compute pass(es), submits, and reads back only
 * what sampling needs (1 token id, k candidates, or the V logits of the last
 * position). No intermediate tensor returns to the CPU.
 *
 * Execution plan per layer (optimized configuration):
 *   ln_1            layernorm            x_a  -> ln
 *   c_attn          matmul +bias         ln   -> qkv        [rows, 3D]
 *   kv_append                            qkv  -> Kc[l], Vc[l] at pos0..
 *   attention       fused causal attn    qkv, Kc, Vc -> att
 *   attn.c_proj     matmul +bias +res    att, x_a -> x_b
 *   ln_2            layernorm            x_b  -> ln
 *   mlp.c_fc        matmul +bias +gelu   ln   -> ff          [rows, F]
 *   mlp.c_proj      matmul +bias +res    ff, x_b -> x_a
 * then: ln_f (last row only) -> lnf;  lm_head = lnf @ wte^T -> logits [V]
 *       optional repetition penalty, argmax / top-k on the GPU.
 *
 * "matmul" is matvec (rows == 1, decode) or tiled (rows > 1, prefill) in the
 * 'auto' strategy; the baseline configuration uses the naive kernel and
 * separate bias / gelu / residual / attention-step kernels instead.
 */
import { headDim, type ModelConfig } from '../../core/config/modelConfig';
import { checkTokens, type ForwardResult, type InferenceEngine, type MemoryReport, type Readback } from '../../core/engine';
import type { LoadedModel } from '../../core/model/modelFormat';
import { BudgetExceededError, DEFAULT_BUDGET_BYTES, GpuMemoryManager } from '../buffers/memoryManager';
import {
  DEFAULT_MATVEC,
  DEFAULT_MATVEC_BT,
  DEFAULT_TILED,
  type KernelContext,
  type KernelDispatch,
  type MatvecConfig,
  type StepInfo,
  type TiledConfig,
  type WeightBuffer,
  argmaxKernel,
  elementwiseKernel,
  embeddingKernel,
  encodeDispatches,
  fusedAttentionKernel,
  kvAppendKernel,
  layerNormKernel,
  matmulKernel,
  penaltyKernel,
  topkKernel,
  unfusedAttentionKernels,
} from '../kernels/kernels';
import { PipelineCache } from '../pipelines/pipelineCache';
import type { WeightFormat } from '../pipelines/shaderTemplate';
import { GpuTimer } from '../profiling/gpuTimer';
import type { GpuRuntime } from '../runtime/gpuRuntime';
import { uploadModelMatrix } from './weights';

export type MatmulStrategy = 'auto' | 'naive' | 'tiled';

export interface GpuEngineOptions {
  weightFormat: WeightFormat;
  matmul: MatmulStrategy;
  attention: 'fused' | 'unfused';
  fuseEpilogues: boolean;
  useSubgroups: boolean;
  tiled: TiledConfig;
  matvec: MatvecConfig;
  matvecBT: MatvecConfig;
  /** Per-kernel timestamp profiling (one compute pass per dispatch). */
  profileKernels: boolean;
  maxTopK: number;
  budgetBytes: number;
  /** Kernel choice per role when matmul === 'auto' (set by the autotuner). */
  autoKernels: AutoKernels;
}

export interface AutoKernels {
  decode: 'matvec' | 'naive';
  lmHead: 'matvecBT' | 'naive';
  prefill: 'tiled' | 'naive';
}

export const DEFAULT_AUTO_KERNELS: AutoKernels = { decode: 'matvec', lmHead: 'matvecBT', prefill: 'tiled' };

export const OPTIMIZED_OPTIONS: GpuEngineOptions = {
  weightFormat: 'f32',
  matmul: 'auto',
  attention: 'fused',
  fuseEpilogues: true,
  useSubgroups: false,
  tiled: DEFAULT_TILED,
  matvec: DEFAULT_MATVEC,
  matvecBT: DEFAULT_MATVEC_BT,
  profileKernels: false,
  maxTopK: 64,
  budgetBytes: DEFAULT_BUDGET_BYTES,
  autoKernels: DEFAULT_AUTO_KERNELS,
};

export const BASELINE_OPTIONS: GpuEngineOptions = { ...OPTIMIZED_OPTIONS, matmul: 'naive', attention: 'unfused', fuseEpilogues: false };

export class DeviceLostError extends Error {}

export interface KernelTiming {
  label: string;
  category: string;
  ms: number;
}

/** Estimated GPU bytes for a model under the given options (checked before any allocation). */
export function estimateGpuMemory(c: ModelConfig, o: Pick<GpuEngineOptions, 'weightFormat' | 'attention' | 'fuseEpilogues' | 'maxTopK'>): MemoryReport {
  const D = c.dModel;
  const F = c.dFF;
  const T = c.contextLength;
  const bpp = o.weightFormat === 'f32' ? 4 : o.weightFormat === 'int8' ? 1 : 2;
  const mats = c.vocabSize * D + c.nLayers * (D * 3 * D + D * D + D * F + F * D);
  const scales = o.weightFormat === 'int8' ? 4 * (c.vocabSize + c.nLayers * (3 * D + D + F + D)) : 0;
  const small = 4 * (T * D + c.nLayers * (4 * D + 3 * D + D + F + D) + 2 * D);
  const weightsBytes = mats * bpp + scales + small;
  const activationsBytes = 4 * (T * D * 4 + T * 3 * D + T * F + D + c.vocabSize);
  const kvCacheBytes = 2 * c.nLayers * T * D * 4;
  let scratchBytes = 4 * (c.vocabSize + 2 * T + 2 * o.maxTopK + 2);
  if (o.attention === 'unfused') scratchBytes += 4 * c.nHeads * T * T;
  if (!o.fuseEpilogues) scratchBytes += 2 * 4 * T * Math.max(3 * D, F);
  return { weightsBytes, activationsBytes, kvCacheBytes, scratchBytes, totalBytes: weightsBytes + activationsBytes + kvCacheBytes + scratchBytes };
}

interface Buffers {
  tokens: GPUBuffer;
  xa: GPUBuffer;
  xb: GPUBuffer;
  ln: GPUBuffer;
  qkv: GPUBuffer;
  att: GPUBuffer;
  ff: GPUBuffer;
  lnf: GPUBuffer;
  logits: GPUBuffer;
  penaltyIds: GPUBuffer;
  penaltyParams: GPUBuffer;
  topkParams: GPUBuffer;
  topkScratch: GPUBuffer;
  argmaxOut: GPUBuffer;
  topkOut: GPUBuffer;
  scores?: GPUBuffer;
  tmp1?: GPUBuffer;
  tmp2?: GPUBuffer;
  kCache: GPUBuffer[];
  vCache: GPUBuffer[];
  stagingLogits: GPUBuffer;
  stagingSmall: GPUBuffer;
}

export class GpuEngine implements InferenceEngine {
  readonly backend = 'webgpu' as const;
  readonly config: ModelConfig;
  readonly options: GpuEngineOptions;
  readonly mm: GpuMemoryManager;
  private readonly pipelines: PipelineCache;
  private ctx!: KernelContext;
  private buf!: Buffers;
  private weights = new Map<string, WeightBuffer>();
  private small = new Map<string, GPUBuffer>();
  /** Model ops for rows == 1 and rows > 1 (they differ only in matmul kernel choice). */
  private decodeOps: KernelDispatch[] = [];
  private prefillOps: KernelDispatch[] = [];
  private penaltyOp!: KernelDispatch;
  private argmaxOp!: KernelDispatch;
  private topkOp!: KernelDispatch;
  private penaltyCount = 0;
  private timer: GpuTimer | null = null;
  private pos = 0;
  private disposed = false;
  lastKernelTimings: KernelTiming[] = [];

  private constructor(
    readonly runtime: GpuRuntime,
    model: LoadedModel,
    options: GpuEngineOptions,
  ) {
    this.config = model.config;
    this.options = options;
    this.mm = new GpuMemoryManager(runtime, options.budgetBytes);
    this.pipelines = new PipelineCache(runtime);
  }

  get description(): string {
    const o = this.options;
    const auto = o.matmul === 'auto' ? `[${o.autoKernels.decode}/${o.autoKernels.lmHead}/${o.autoKernels.prefill}]` : '';
    return `WebGPU (${o.weightFormat} weights, matmul=${o.matmul}${auto}, attention=${o.attention}, fused epilogues=${o.fuseEpilogues}${this.ctx?.reduce === 'subgroup' ? ', subgroup reductions' : ''})`;
  }

  get position(): number {
    return this.pos;
  }

  get pipelineCount(): number {
    return this.pipelines.compileCount;
  }

  static async create(runtime: GpuRuntime, model: LoadedModel, opts: Partial<GpuEngineOptions> = {}): Promise<GpuEngine> {
    const options = { ...OPTIMIZED_OPTIONS, ...opts };
    if (options.weightFormat === 'f16native' && !runtime.has('shader-f16')) {
      throw new Error("weight format 'f16native' requires the 'shader-f16' feature, which this adapter/device does not provide");
    }
    if (options.useSubgroups && !runtime.has('subgroups')) throw new Error("useSubgroups requires the 'subgroups' feature");
    if (options.maxTopK < 1 || options.maxTopK > 256) throw new Error('maxTopK must be in [1, 256]');
    const e = new GpuEngine(runtime, model, options);
    try {
      await e.build(model);
    } catch (err) {
      e.dispose();
      throw err;
    }
    return e;
  }

  private async build(model: LoadedModel): Promise<void> {
    const c = this.config;
    const o = this.options;
    const device = this.runtime.device;
    const hd = headDim(c);
    if (hd % 4 !== 0 || hd > 128) throw new Error(`head_dim ${hd} unsupported (needs % 4 == 0 and <= 128)`);
    const wgStorage = 4 * (c.contextLength + 32 * 4 + 64);
    if (wgStorage > device.limits.maxComputeWorkgroupStorageSize) {
      throw new Error(`context length ${c.contextLength} needs ${wgStorage} B workgroup storage; device allows ${device.limits.maxComputeWorkgroupStorageSize}`);
    }
    const est = estimateGpuMemory(c, o);
    this.mm.ensureFits(est.totalBytes, `model "${model.manifest.name}" (${o.weightFormat})`);

    const S = GPUBufferUsage.STORAGE;
    const CS = GPUBufferUsage.COPY_SRC;
    const CD = GPUBufferUsage.COPY_DST;
    const D = c.dModel;
    const F = c.dFF;
    const T = c.contextLength;
    const V = c.vocabSize;
    const mm = this.mm;
    const stepBuffer = mm.allocate('step', 'uniforms', 16, GPUBufferUsage.UNIFORM | CD);
    const dummy = mm.allocate('dummy', 'scratch', 16, S);
    this.ctx = { device, mm, pipelines: this.pipelines, stepBuffer, dummy, reduce: o.useSubgroups ? 'subgroup' : 'workgroup' };

    // --- weights
    const mat = (name: string, axis: 'row' | 'col') => this.weights.set(name, uploadModelMatrix(mm, model, name, o.weightFormat, axis));
    const vec = (name: string) => this.small.set(name, mm.upload(name, 'weights', model.tensorF32(name)));
    mat('wte', 'row');
    vec('wpe');
    for (let l = 0; l < c.nLayers; l++) {
      const p = `h.${l}.`;
      for (const n of ['ln_1.weight', 'ln_1.bias', 'attn.c_attn.bias', 'attn.c_proj.bias', 'ln_2.weight', 'ln_2.bias', 'mlp.c_fc.bias', 'mlp.c_proj.bias']) vec(p + n);
      for (const n of ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']) mat(p + n, 'col');
    }
    vec('ln_f.weight');
    vec('ln_f.bias');

    // --- activations / scratch (sized for a full context so no allocation happens during generation)
    const act = (label: string, bytes: number, usage = S) => mm.allocate(label, 'activations', bytes, usage);
    const scr = (label: string, bytes: number, usage = S) => mm.allocate(label, 'scratch', bytes, usage);
    const buf: Buffers = {
      tokens: act('tokens', 4 * T, S | CD),
      xa: act('x_a', 4 * T * D),
      xb: act('x_b', 4 * T * D),
      ln: act('ln', 4 * T * D),
      qkv: act('qkv', 4 * T * 3 * D),
      att: act('att', 4 * T * D),
      ff: act('ff', 4 * T * F),
      lnf: act('lnf', 4 * D),
      logits: act('logits', 4 * V, S | CS),
      penaltyIds: scr('penalty.ids', 4 * T, S | CD),
      penaltyParams: mm.allocate('penalty.params', 'uniforms', 16, GPUBufferUsage.UNIFORM | CD),
      topkParams: mm.allocate('topk.params', 'uniforms', 16, GPUBufferUsage.UNIFORM | CD),
      topkScratch: scr('topk.scratch', 4 * V),
      argmaxOut: scr('argmax.out', 8, S | CS),
      topkOut: scr('topk.out', 8 * o.maxTopK, S | CS),
      kCache: [],
      vCache: [],
      stagingLogits: mm.allocate('staging.logits', 'staging', 4 * V, GPUBufferUsage.MAP_READ | CD),
      stagingSmall: mm.allocate('staging.small', 'staging', 8 * o.maxTopK, GPUBufferUsage.MAP_READ | CD),
    };
    if (o.attention === 'unfused') buf.scores = scr('attn.scores', 4 * c.nHeads * T * T);
    if (!o.fuseEpilogues) {
      buf.tmp1 = scr('tmp1', 4 * T * Math.max(3 * D, F));
      buf.tmp2 = scr('tmp2', 4 * T * Math.max(3 * D, F));
    }
    for (let l = 0; l < c.nLayers; l++) {
      buf.kCache.push(mm.allocate(`k_cache.${l}`, 'kv-cache', 4 * T * D, S));
      buf.vCache.push(mm.allocate(`v_cache.${l}`, 'kv-cache', 4 * T * D, S));
    }
    this.buf = buf;

    // --- plan
    this.decodeOps = await this.buildPlan('decode');
    this.prefillOps = await this.buildPlan('prefill');
    const ctx = this.ctx;
    this.penaltyOp = await penaltyKernel(ctx, { label: 'repetition_penalty', ids: buf.penaltyIds, logits: buf.logits, params: buf.penaltyParams, count: () => this.penaltyCount });
    this.argmaxOp = await argmaxKernel(ctx, { label: 'argmax', logits: buf.logits, out: buf.argmaxOut, V });
    this.topkOp = await topkKernel(ctx, { label: 'topk', logits: buf.logits, scratch: buf.topkScratch, out: buf.topkOut, params: buf.topkParams });

    if (GpuTimer.supported(device)) this.timer = new GpuTimer(device, 1024);
    // Surface any asynchronous validation error from setup now rather than mid-generation.
    await this.runtime.checked('engine setup', () => undefined);
  }

  private matmulKind(mode: 'decode' | 'prefill', transposeB: boolean): 'naive' | 'tiled' | 'matvec' | 'matvecBT' {
    const m = this.options.matmul;
    if (m === 'naive') return 'naive';
    if (m === 'tiled') return 'tiled';
    const k = this.options.autoKernels;
    if (mode === 'prefill') return k.prefill;
    return transposeB ? k.lmHead : k.decode;
  }

  private async buildPlan(mode: 'decode' | 'prefill'): Promise<KernelDispatch[]> {
    const c = this.config;
    const o = this.options;
    const ctx = this.ctx;
    const b = this.buf;
    const D = c.dModel;
    const F = c.dFF;
    const dims = { D, H: c.nHeads, hd: headDim(c), ctx: c.contextLength };
    const kind = this.matmulKind(mode, false);
    const mmCfg = { tiled: o.tiled, matvec: o.matvec };
    const W = (n: string) => this.weights.get(n)!;
    const P = (n: string) => this.small.get(n)!;
    const ops: KernelDispatch[] = [];

    ops.push(await embeddingKernel(ctx, { label: 'embedding', tokens: b.tokens, wte: W('wte'), wpe: P('wpe'), X: b.xa, D, V: c.vocabSize }));

    /** out = act(in @ W + bias) (+ residual), fused or as separate kernels. */
    const linear = async (label: string, input: GPUBuffer, w: WeightBuffer, bias: GPUBuffer, out: GPUBuffer, K: number, N: number, gelu: boolean, residual?: GPUBuffer) => {
      if (o.fuseEpilogues) {
        ops.push(await matmulKernel(ctx, { label, kind, A: input, W: w, C: out, K, N, bias, gelu, residual, ...mmCfg }));
        return;
      }
      const t1 = b.tmp1!;
      const t2 = b.tmp2!;
      ops.push(await matmulKernel(ctx, { label, kind, A: input, W: w, C: t1, K, N, ...mmCfg }));
      const finalNeedsGelu = gelu;
      const finalNeedsRes = !!residual;
      ops.push(await elementwiseKernel(ctx, { label: `${label}.bias`, op: 'biasAdd', A: t1, B: bias, C: finalNeedsGelu || finalNeedsRes ? t2 : out, cols: N }));
      if (finalNeedsGelu) ops.push(await elementwiseKernel(ctx, { label: `${label}.gelu`, op: 'gelu', A: t2, C: finalNeedsRes ? t1 : out, cols: N }));
      if (finalNeedsRes) ops.push(await elementwiseKernel(ctx, { label: `${label}.residual`, op: 'add', A: finalNeedsGelu ? t1 : t2, B: residual, C: out, cols: N }));
    };

    for (let l = 0; l < c.nLayers; l++) {
      const p = `h.${l}.`;
      ops.push(await layerNormKernel(ctx, { label: `${p}ln_1`, X: b.xa, gamma: P(p + 'ln_1.weight'), beta: P(p + 'ln_1.bias'), Y: b.ln, D, eps: c.layerNormEps }));
      await linear(`${p}attn.c_attn`, b.ln, W(p + 'attn.c_attn.weight'), P(p + 'attn.c_attn.bias'), b.qkv, D, 3 * D, false);
      ops.push(await kvAppendKernel(ctx, { label: `${p}kv_append`, QKV: b.qkv, Kc: b.kCache[l], Vc: b.vCache[l], dims }));
      if (o.attention === 'fused') {
        ops.push(await fusedAttentionKernel(ctx, { label: `${p}attention`, QKV: b.qkv, Kc: b.kCache[l], Vc: b.vCache[l], Out: b.att, dims }));
      } else {
        ops.push(...(await unfusedAttentionKernels(ctx, { label: `${p}attention`, QKV: b.qkv, Kc: b.kCache[l], Vc: b.vCache[l], Scores: b.scores!, Out: b.att, dims })));
      }
      await linear(`${p}attn.c_proj`, b.att, W(p + 'attn.c_proj.weight'), P(p + 'attn.c_proj.bias'), b.xb, D, D, false, b.xa);
      ops.push(await layerNormKernel(ctx, { label: `${p}ln_2`, X: b.xb, gamma: P(p + 'ln_2.weight'), beta: P(p + 'ln_2.bias'), Y: b.ln, D, eps: c.layerNormEps }));
      await linear(`${p}mlp.c_fc`, b.ln, W(p + 'mlp.c_fc.weight'), P(p + 'mlp.c_fc.bias'), b.ff, D, F, true);
      await linear(`${p}mlp.c_proj`, b.ff, W(p + 'mlp.c_proj.weight'), P(p + 'mlp.c_proj.bias'), b.xa, F, D, false, b.xb);
    }
    ops.push(await layerNormKernel(ctx, { label: 'ln_f', X: b.xa, gamma: P('ln_f.weight'), beta: P('ln_f.bias'), Y: b.lnf, D, eps: c.layerNormEps, lastRowOnly: true }));
    const headKind = this.options.matmul === 'auto' ? this.options.autoKernels.lmHead : this.matmulKind(mode, true);
    ops.push(await matmulKernel(ctx, {
      label: 'lm_head', category: `matmul:${headKind}`, kind: headKind, A: b.lnf, W: W('wte'), C: b.logits, K: D, N: c.vocabSize, transposeB: true, rowsOverride: 1,
      tiled: o.tiled, matvec: o.matvecBT,
    }));
    return ops;
  }

  reset(): void {
    this.pos = 0;
  }

  /** The dispatch list actually executed per forward pass (for the Architecture Explorer). */
  planSummary(): { decode: { label: string; category: string }[]; prefill: { label: string; category: string }[] } {
    const m = (ops: KernelDispatch[]) => ops.map((o) => ({ label: o.label, category: o.category }));
    return { decode: m(this.decodeOps), prefill: m(this.prefillOps) };
  }

  private checkAlive(): void {
    if (this.runtime.lost) throw new DeviceLostError(`GPU device lost (${this.runtime.lostReason})`);
    if (this.disposed) throw new Error('engine has been disposed');
  }

  /** Upload ids for the repetition-penalty kernel. Returns whether the kernel should run. */
  private preparePenalty(r: Readback): boolean {
    if (r.kind === 'logits' || r.penalty === undefined || r.penalty === 1 || !r.penaltyTokens?.length) {
      this.penaltyCount = 0;
      return false;
    }
    const ids = Uint32Array.from(new Set(r.penaltyTokens.filter((t) => t >= 0 && t < this.config.vocabSize))).subarray(0, this.config.contextLength);
    this.penaltyCount = ids.length;
    const q = this.runtime.device.queue;
    q.writeBuffer(this.buf.penaltyIds, 0, ids);
    const params = new ArrayBuffer(16);
    new Uint32Array(params)[0] = ids.length;
    new Float32Array(params)[1] = r.penalty;
    q.writeBuffer(this.buf.penaltyParams, 0, params);
    return ids.length > 0;
  }

  async forward(tokens: number[], readback: Readback): Promise<ForwardResult> {
    this.checkAlive();
    checkTokens(this.config, this.pos, tokens);
    const t0 = performance.now();
    const device = this.runtime.device;
    const q = device.queue;
    const step: StepInfo = { rows: tokens.length, pos0: this.pos, total: this.pos + tokens.length };
    q.writeBuffer(this.ctx.stepBuffer, 0, new Uint32Array([step.rows, step.pos0, step.total, 0]));
    q.writeBuffer(this.buf.tokens, 0, Uint32Array.from(tokens));

    const ops = [...(step.rows === 1 ? this.decodeOps : this.prefillOps)];
    if (this.preparePenalty(readback)) ops.push(this.penaltyOp);
    let k = 0;
    if (readback.kind === 'argmax') ops.push(this.argmaxOp);
    else if (readback.kind === 'topk') {
      k = Math.min(readback.k, this.options.maxTopK, this.config.vocabSize);
      if (k < 1) throw new Error('top-k readback needs k >= 1');
      q.writeBuffer(this.buf.topkParams, 0, new Uint32Array([this.config.vocabSize, k, 0, 0]));
      ops.push(this.topkOp);
    }

    const encoder = device.createCommandEncoder({ label: 'forward' });
    const timer = this.timer;
    if (timer && this.options.profileKernels && ops.length <= timer.capacity) {
      for (const op of ops) {
        const pass = encoder.beginComputePass({ label: op.label, timestampWrites: timer.passWrites(`${op.category}|${op.label}`) });
        encodeDispatches(pass, [op], step);
        pass.end();
      }
    } else {
      const pass = encoder.beginComputePass({ label: 'forward', timestampWrites: timer?.passWrites('total|forward') });
      encodeDispatches(pass, ops, step);
      pass.end();
    }
    timer?.resolve(encoder);

    let staging: GPUBuffer;
    let bytes: number;
    if (readback.kind === 'logits') {
      staging = this.buf.stagingLogits;
      bytes = 4 * this.config.vocabSize;
      encoder.copyBufferToBuffer(this.buf.logits, 0, staging, 0, bytes);
    } else if (readback.kind === 'argmax') {
      staging = this.buf.stagingSmall;
      bytes = 8;
      encoder.copyBufferToBuffer(this.buf.argmaxOut, 0, staging, 0, bytes);
    } else {
      staging = this.buf.stagingSmall;
      bytes = 8 * k;
      encoder.copyBufferToBuffer(this.buf.topkOut, 0, staging, 0, bytes);
    }
    q.submit([encoder.finish()]);
    const tSubmit = performance.now();

    try {
      await staging.mapAsync(GPUMapMode.READ, 0, bytes);
    } catch (e) {
      this.checkAlive();
      throw e;
    }
    const data = staging.getMappedRange(0, bytes).slice(0);
    staging.unmap();
    const tRead = performance.now();
    this.pos = step.total;

    const result: ForwardResult = { timings: { wallMs: 0, encodeMs: tSubmit - t0, readbackMs: tRead - tSubmit } };
    if (readback.kind === 'logits') result.logits = new Float32Array(data);
    else if (readback.kind === 'argmax') result.argmax = new Uint32Array(data)[0];
    else {
      const u = new Uint32Array(data);
      const f = new Float32Array(data);
      const ids = new Int32Array(k);
      const lg = new Float32Array(k);
      for (let i = 0; i < k; i++) {
        ids[i] = u[2 * i];
        lg[i] = f[2 * i + 1];
      }
      result.topk = { ids, logits: lg };
    }
    if (timer) {
      const t = await timer.read();
      this.lastKernelTimings = t.map(({ label, ms }) => {
        const [category, name] = label.split('|');
        return { label: name, category, ms };
      });
      result.timings.gpuMs = t.reduce((s, x) => s + x.ms, 0);
    }
    result.timings.wallMs = performance.now() - t0;
    return result;
  }

  /**
   * Logits for every new row [rows, V] (test/debug path). Runs ln_f over all
   * rows and a tiled transposed matmul. Allocates its buffers on first use.
   */
  async forwardAllLogits(tokens: number[]): Promise<Float32Array> {
    this.checkAlive();
    checkTokens(this.config, this.pos, tokens);
    const c = this.config;
    const bytes = 4 * tokens.length * c.vocabSize;
    const lnAll = this.mm.allocate('debug.lnf_all', 'scratch', 4 * tokens.length * c.dModel, GPUBufferUsage.STORAGE);
    const out = this.mm.allocate('debug.logits_all', 'scratch', bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const staging = this.mm.allocate('debug.staging', 'staging', bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    try {
      const ctx = this.ctx;
      const extra = [
        await layerNormKernel(ctx, { label: 'debug.ln_f', X: this.buf.xa, gamma: this.small.get('ln_f.weight')!, beta: this.small.get('ln_f.bias')!, Y: lnAll, D: c.dModel, eps: c.layerNormEps }),
        await matmulKernel(ctx, { label: 'debug.lm_head', kind: this.options.matmul === 'naive' ? 'naive' : 'tiled', A: lnAll, W: this.weights.get('wte')!, C: out, K: c.dModel, N: c.vocabSize, transposeB: true, tiled: this.options.tiled }),
      ];
      const step: StepInfo = { rows: tokens.length, pos0: this.pos, total: this.pos + tokens.length };
      const device = this.runtime.device;
      device.queue.writeBuffer(this.ctx.stepBuffer, 0, new Uint32Array([step.rows, step.pos0, step.total, 0]));
      device.queue.writeBuffer(this.buf.tokens, 0, Uint32Array.from(tokens));
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      encodeDispatches(pass, [...(step.rows === 1 ? this.decodeOps : this.prefillOps), ...extra], step);
      pass.end();
      enc.copyBufferToBuffer(out, 0, staging, 0, bytes);
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(staging.getMappedRange().slice(0, bytes));
      staging.unmap();
      this.pos = step.total;
      return result;
    } finally {
      this.mm.release(lnAll);
      this.mm.release(out);
      this.mm.release(staging);
    }
  }

  memory(): MemoryReport {
    const c = this.mm.byCategory();
    return {
      weightsBytes: c.weights,
      activationsBytes: c.activations + c.uniforms,
      kvCacheBytes: c['kv-cache'],
      scratchBytes: c.scratch + c.staging,
      totalBytes: this.mm.totalBytes(),
      budgetBytes: this.mm.budgetBytes,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.timer?.destroy();
    this.mm.releaseAll();
  }
}

export { BudgetExceededError };
