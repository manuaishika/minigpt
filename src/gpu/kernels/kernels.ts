/**
 * Kernel factories. Each returns a `KernelDispatch`: a compiled pipeline, a
 * bind group created once, and a grid function evaluated per forward pass
 * (grid sizes depend on the number of new rows / visible keys).
 *
 * Binding conventions (see shaders/):
 *   0 = per-op uniform params, 1 = shared Step uniform, 2.. = tensors,
 *   10 = weight matrix W, 11 = int8 scales WS.
 */
import type { GpuMemoryManager } from '../buffers/memoryManager';
import type { PipelineCache } from '../pipelines/pipelineCache';
import type { WeightFormat } from '../pipelines/shaderTemplate';

export interface StepInfo {
  rows: number;
  pos0: number;
  total: number;
}

export type Grid = [number, number, number];

export interface KernelDispatch {
  label: string;
  category: string;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  grid: (s: StepInfo) => Grid;
}

export interface KernelContext {
  device: GPUDevice;
  mm: GpuMemoryManager;
  pipelines: PipelineCache;
  /** 16-byte uniform: rows, pos0, total, pad. */
  stepBuffer: GPUBuffer;
  /** Placeholder bound to unused optional inputs (bias / residual). */
  dummy: GPUBuffer;
  reduce: 'workgroup' | 'subgroup';
}

/** A weight matrix on the GPU in one of the supported storage formats. */
export interface WeightBuffer {
  format: WeightFormat;
  buffer: GPUBuffer;
  scales?: GPUBuffer; // int8 only
  /** Logical shape [rows, cols] as stored. */
  shape: [number, number];
}

const cdiv = (a: number, b: number): number => Math.ceil(a / b);

export function uniformBuffer(ctx: KernelContext, label: string, words: (number | { f: number })[]): GPUBuffer {
  const data = new ArrayBuffer(Math.max(16, Math.ceil((words.length * 4) / 16) * 16));
  const u = new Uint32Array(data);
  const f = new Float32Array(data);
  words.forEach((w, i) => {
    if (typeof w === 'number') u[i] = w;
    else f[i] = w.f;
  });
  const buf = ctx.mm.allocate(label, 'uniforms', data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  ctx.device.queue.writeBuffer(buf, 0, data);
  return buf;
}

function makeBindGroup(ctx: KernelContext, label: string, pipeline: GPUComputePipeline, entries: Record<number, GPUBuffer>): GPUBindGroup {
  return ctx.device.createBindGroup({
    label,
    layout: pipeline.getBindGroupLayout(0),
    entries: Object.entries(entries).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
  });
}

function weightEntries(w: WeightBuffer): Record<number, GPUBuffer> {
  return w.format === 'int8' ? { 10: w.buffer, 11: w.scales! } : { 10: w.buffer };
}

// ---------------------------------------------------------------- matmul
export type MatmulKind = 'naive' | 'tiled' | 'matvec' | 'matvecBT';

export interface TiledConfig { WG_X: number; WG_Y: number; TM: number; TN: number; BK: number }
export interface MatvecConfig { WG_X: number; WG_Y: number }

export const DEFAULT_TILED: TiledConfig = { WG_X: 16, WG_Y: 16, TM: 4, TN: 4, BK: 16 };
export const DEFAULT_MATVEC: MatvecConfig = { WG_X: 64, WG_Y: 4 };
export const DEFAULT_MATVEC_BT: MatvecConfig = { WG_X: 32, WG_Y: 8 };

export interface MatmulSpec {
  label: string;
  category?: string;
  kind: MatmulKind;
  A: GPUBuffer; // [M, K] f32
  W: WeightBuffer; // [K, N] or [N, K] if transposeB
  C: GPUBuffer; // [M, N] f32
  K: number;
  N: number;
  transposeB?: boolean;
  bias?: GPUBuffer;
  gelu?: boolean;
  residual?: GPUBuffer;
  /** Fixed row count; 0 = use Step.rows. */
  rowsOverride?: number;
  tiled?: TiledConfig;
  matvec?: MatvecConfig;
}

export async function matmulKernel(ctx: KernelContext, s: MatmulSpec): Promise<KernelDispatch> {
  const transposeB = Boolean(s.transposeB);
  if (s.kind === 'matvec' && transposeB) throw new Error('use matvecBT for transposed weights');
  if (s.kind === 'matvecBT' && !transposeB) throw new Error('matvecBT requires transposeB');
  const flags = { HAS_BIAS: !!s.bias, ACT_GELU: !!s.gelu, ADD_RESIDUAL: !!s.residual, TRANSPOSE_B: transposeB };
  const rowsOf = (st: StepInfo) => s.rowsOverride || st.rows;
  let path: string;
  let defines: Record<string, number | boolean>;
  let grid: (st: StepInfo) => Grid;
  switch (s.kind) {
    case 'naive':
      path = 'matmul/matmul_naive.wgsl';
      defines = flags;
      grid = (st) => [cdiv(s.N, 16), cdiv(rowsOf(st), 16), 1];
      break;
    case 'tiled': {
      const t = s.tiled ?? DEFAULT_TILED;
      path = 'matmul/matmul_tiled.wgsl';
      defines = { ...flags, ...t };
      grid = (st) => [cdiv(s.N, t.WG_X * t.TN), cdiv(rowsOf(st), t.WG_Y * t.TM), 1];
      break;
    }
    case 'matvec': {
      const c = s.matvec ?? DEFAULT_MATVEC;
      path = 'matmul/matvec.wgsl';
      defines = { ...flags, ...c };
      grid = (st) => [cdiv(s.N, c.WG_X), rowsOf(st), 1];
      break;
    }
    case 'matvecBT': {
      const c = s.matvec ?? DEFAULT_MATVEC_BT;
      path = 'matmul/matvec_bt.wgsl';
      defines = { ...flags, ...c };
      grid = (st) => [cdiv(s.N, c.WG_Y), rowsOf(st), 1];
      break;
    }
  }
  const pipeline = await ctx.pipelines.get(path, { defines, weights: s.W.format });
  const params = uniformBuffer(ctx, `${s.label}.params`, [s.K, s.N, s.rowsOverride ?? 0, 0]);
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, {
    0: params, 1: ctx.stepBuffer, 2: s.A, 3: s.bias ?? ctx.dummy, 4: s.residual ?? ctx.dummy, 5: s.C, ...weightEntries(s.W),
  });
  return { label: s.label, category: s.category ?? `matmul:${s.kind}`, pipeline, bindGroup, grid };
}

// ------------------------------------------------------------- layernorm
export async function layerNormKernel(
  ctx: KernelContext,
  s: { label: string; X: GPUBuffer; gamma: GPUBuffer; beta: GPUBuffer; Y: GPUBuffer; D: number; eps: number; lastRowOnly?: boolean; rowsOverride?: number },
): Promise<KernelDispatch> {
  const WG = 256;
  const pipeline = await ctx.pipelines.get('normalization/layernorm.wgsl', { defines: { WG }, reduce: ctx.reduce });
  const params = uniformBuffer(ctx, `${s.label}.params`, [s.D, { f: s.eps }, s.lastRowOnly ? 1 : 0, s.rowsOverride ?? 0]);
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: params, 1: ctx.stepBuffer, 2: s.X, 3: s.gamma, 4: s.beta, 5: s.Y });
  return { label: s.label, category: 'layernorm', pipeline, bindGroup, grid: (st) => [s.lastRowOnly ? 1 : s.rowsOverride || st.rows, 1, 1] };
}

// ----------------------------------------------------------- elementwise
export const ELEMENTWISE_OPS = { add: 0, mul: 1, scale: 2, biasAdd: 3, gelu: 4 } as const;
export type ElementwiseOp = keyof typeof ELEMENTWISE_OPS;

export async function elementwiseKernel(
  ctx: KernelContext,
  s: { label: string; op: ElementwiseOp; A: GPUBuffer; B?: GPUBuffer; C: GPUBuffer; cols: number; rowsOverride?: number; scalar?: number },
): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('elementwise/elementwise.wgsl', { defines: { OP: ELEMENTWISE_OPS[s.op] } });
  const params = uniformBuffer(ctx, `${s.label}.params`, [s.cols, s.rowsOverride ?? 0, { f: s.scalar ?? 1 }, 0]);
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: params, 1: ctx.stepBuffer, 2: s.A, 3: s.B ?? ctx.dummy, 4: s.C });
  return {
    label: s.label,
    category: s.op === 'gelu' ? 'gelu' : 'elementwise',
    pipeline,
    bindGroup,
    grid: (st) => {
      const nwg = cdiv((s.rowsOverride || st.rows) * s.cols, 256);
      const x = Math.min(nwg, 65535);
      return [x, cdiv(nwg, x), 1];
    },
  };
}

// ------------------------------------------------------------- embedding
export async function embeddingKernel(
  ctx: KernelContext,
  s: { label: string; tokens: GPUBuffer; wte: WeightBuffer; wpe: GPUBuffer; X: GPUBuffer; D: number; V: number },
): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('embedding/embedding.wgsl', { weights: s.wte.format });
  const params = uniformBuffer(ctx, `${s.label}.params`, [s.D, s.V, 0, 0]);
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: params, 1: ctx.stepBuffer, 2: s.tokens, 3: s.wpe, 4: s.X, ...weightEntries(s.wte) });
  return { label: s.label, category: 'embedding', pipeline, bindGroup, grid: (st) => [cdiv(s.D, 64), st.rows, 1] };
}

// ------------------------------------------------------------- attention
export interface AttnDims { D: number; H: number; hd: number; ctx: number }

function attnParams(ctx: KernelContext, label: string, d: AttnDims): GPUBuffer {
  return uniformBuffer(ctx, `${label}.params`, [d.D, d.H, d.hd, d.ctx, { f: 1 / Math.sqrt(d.hd) }, 0, 0, 0]);
}

export async function kvAppendKernel(ctx: KernelContext, s: { label: string; QKV: GPUBuffer; Kc: GPUBuffer; Vc: GPUBuffer; dims: AttnDims }): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('attention/kv_append.wgsl');
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: attnParams(ctx, s.label, s.dims), 1: ctx.stepBuffer, 2: s.QKV, 3: s.Kc, 4: s.Vc });
  return { label: s.label, category: 'kv-append', pipeline, bindGroup, grid: (st) => [cdiv(s.dims.D, 64), st.rows, 1] };
}

export async function fusedAttentionKernel(
  ctx: KernelContext,
  s: { label: string; QKV: GPUBuffer; Kc: GPUBuffer; Vc: GPUBuffer; Out: GPUBuffer; dims: AttnDims },
): Promise<KernelDispatch> {
  if (s.dims.hd % 4 !== 0 || s.dims.hd > 128) throw new Error(`fused attention requires head_dim % 4 == 0 and <= 128 (got ${s.dims.hd})`);
  const WG = 64;
  const pipeline = await ctx.pipelines.get('attention/attention_fused.wgsl', { defines: { WG, MAX_CTX: s.dims.ctx } });
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: attnParams(ctx, s.label, s.dims), 1: ctx.stepBuffer, 2: s.QKV, 3: s.Kc, 4: s.Vc, 5: s.Out });
  return { label: s.label, category: 'attention', pipeline, bindGroup, grid: (st) => [s.dims.H, st.rows, 1] };
}

/** Unfused attention: scores -> causal mask -> softmax -> weighted values (4 dispatches). */
export async function unfusedAttentionKernels(
  ctx: KernelContext,
  s: { label: string; QKV: GPUBuffer; Kc: GPUBuffer; Vc: GPUBuffer; Scores: GPUBuffer; Out: GPUBuffer; dims: AttnDims },
): Promise<KernelDispatch[]> {
  const d = s.dims;
  const p = attnParams(ctx, s.label, d);
  const [scoresP, maskP, smP, avP] = await Promise.all([
    ctx.pipelines.get('attention/attn_scores.wgsl'),
    ctx.pipelines.get('attention/causal_mask.wgsl'),
    ctx.pipelines.get('activation/softmax.wgsl', { defines: { WG: 64 } }),
    ctx.pipelines.get('attention/attn_av.wgsl'),
  ]);
  const smParams = uniformBuffer(ctx, `${s.label}.softmax.params`, [0, d.ctx, 1, d.ctx]);
  return [
    { label: `${s.label}.scores`, category: 'attention', pipeline: scoresP, bindGroup: makeBindGroup(ctx, s.label, scoresP, { 0: p, 1: ctx.stepBuffer, 2: s.QKV, 3: s.Kc, 4: s.Scores }), grid: (st) => [cdiv(st.total, 64), st.rows, d.H] },
    { label: `${s.label}.mask`, category: 'attention', pipeline: maskP, bindGroup: makeBindGroup(ctx, s.label, maskP, { 0: p, 1: ctx.stepBuffer, 2: s.Scores }), grid: (st) => [cdiv(st.total, 64), st.rows, d.H] },
    { label: `${s.label}.softmax`, category: 'attention', pipeline: smP, bindGroup: makeBindGroup(ctx, s.label, smP, { 0: smParams, 1: ctx.stepBuffer, 2: s.Scores }), grid: (st) => [st.rows, d.H, 1] },
    { label: `${s.label}.av`, category: 'attention', pipeline: avP, bindGroup: makeBindGroup(ctx, s.label, avP, { 0: p, 1: ctx.stepBuffer, 2: s.Scores, 3: s.Vc, 4: s.Out }), grid: (st) => [cdiv(d.hd, 64), st.rows, d.H] },
  ];
}

/** Standalone row softmax (generic, fixed cols). */
export async function softmaxKernel(ctx: KernelContext, s: { label: string; X: GPUBuffer; rows: number; cols: number }): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('activation/softmax.wgsl', { defines: { WG: 64 } });
  const params = uniformBuffer(ctx, `${s.label}.params`, [s.cols, s.cols, 0, 0]);
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: params, 1: ctx.stepBuffer, 2: s.X });
  return { label: s.label, category: 'softmax', pipeline, bindGroup, grid: () => [s.rows, 1, 1] };
}

// -------------------------------------------------------------- sampling
export async function penaltyKernel(
  ctx: KernelContext,
  s: { label: string; ids: GPUBuffer; logits: GPUBuffer; params: GPUBuffer; count: () => number },
): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('sampling/repetition_penalty.wgsl');
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: s.params, 2: s.ids, 3: s.logits });
  return { label: s.label, category: 'sampling', pipeline, bindGroup, grid: () => [cdiv(s.count(), 64), 1, 1] };
}

export async function argmaxKernel(ctx: KernelContext, s: { label: string; logits: GPUBuffer; out: GPUBuffer; V: number }): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('sampling/argmax.wgsl', { defines: { WG: 256 } });
  const params = uniformBuffer(ctx, `${s.label}.params`, [s.V, 0, 0, 0]);
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: params, 2: s.logits, 3: s.out });
  return { label: s.label, category: 'sampling', pipeline, bindGroup, grid: () => [1, 1, 1] };
}

export async function topkKernel(
  ctx: KernelContext,
  s: { label: string; logits: GPUBuffer; scratch: GPUBuffer; out: GPUBuffer; params: GPUBuffer },
): Promise<KernelDispatch> {
  const pipeline = await ctx.pipelines.get('sampling/topk.wgsl', { defines: { WG: 256 } });
  const bindGroup = makeBindGroup(ctx, s.label, pipeline, { 0: s.params, 2: s.logits, 3: s.scratch, 4: s.out });
  return { label: s.label, category: 'sampling', pipeline, bindGroup, grid: () => [1, 1, 1] };
}

/** Record dispatches into a single compute pass (zero-sized grids are skipped). */
export function encodeDispatches(pass: GPUComputePassEncoder, ops: KernelDispatch[], step: StepInfo): void {
  for (const op of ops) {
    const [x, y, z] = op.grid(step);
    if (x === 0 || y === 0 || z === 0) continue;
    pass.setPipeline(op.pipeline);
    pass.setBindGroup(0, op.bindGroup);
    pass.dispatchWorkgroups(x, y, z);
  }
}
