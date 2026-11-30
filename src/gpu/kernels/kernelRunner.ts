/**
 * Runs individual kernels on host data: upload -> dispatch -> read back.
 * Used by the GPU correctness tests (tests/browser) and the Benchmark Lab.
 * Every call allocates through the memory manager and frees its buffers.
 */
import { GpuMemoryManager } from '../buffers/memoryManager';
import { PipelineCache } from '../pipelines/pipelineCache';
import type { WeightFormat } from '../pipelines/shaderTemplate';
import { GpuTimer } from '../profiling/gpuTimer';
import type { GpuRuntime } from '../runtime/gpuRuntime';
import { uploadMatrixF32Data } from '../model/weights';
import {
  type ElementwiseOp,
  type KernelContext,
  type KernelDispatch,
  type MatmulKind,
  type MatvecConfig,
  type StepInfo,
  type TiledConfig,
  argmaxKernel,
  elementwiseKernel,
  embeddingKernel,
  encodeDispatches,
  fusedAttentionKernel,
  kvAppendKernel,
  layerNormKernel,
  matmulKernel,
  penaltyKernel,
  softmaxKernel,
  topkKernel,
  unfusedAttentionKernels,
  uniformBuffer,
} from './kernels';

export interface TimedRun {
  /** Median GPU time per iteration from timestamp queries (ms), if supported. */
  gpuMs?: number;
  /** Median wall time per iteration, submit -> onSubmittedWorkDone (ms). */
  wallMs: number;
  samplesGpu: number[];
  samplesWall: number[];
}

const median = (a: number[]): number => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.floor(s.length / 2)] : NaN;
};

export class KernelRunner {
  readonly mm: GpuMemoryManager;
  readonly pipelines: PipelineCache;
  private readonly timer: GpuTimer | null;

  constructor(readonly runtime: GpuRuntime, reduce: 'workgroup' | 'subgroup' = 'workgroup') {
    this.mm = new GpuMemoryManager(runtime, 2 * 1024 ** 3);
    this.pipelines = new PipelineCache(runtime);
    this.timer = GpuTimer.supported(runtime.device) ? new GpuTimer(runtime.device, 64) : null;
    this.reduce = reduce;
  }

  reduce: 'workgroup' | 'subgroup';

  private newCtx(step: StepInfo): KernelContext {
    const device = this.runtime.device;
    const stepBuffer = this.mm.allocate('step', 'uniforms', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(stepBuffer, 0, new Uint32Array([step.rows, step.pos0, step.total, 0]));
    const dummy = this.mm.allocate('dummy', 'scratch', 16, GPUBufferUsage.STORAGE);
    return { device, mm: this.mm, pipelines: this.pipelines, stepBuffer, dummy, reduce: this.reduce };
  }

  private input(data: ArrayBufferView, label = 'in'): GPUBuffer {
    return this.mm.upload(label, 'scratch', data, GPUBufferUsage.COPY_SRC);
  }

  private output(n: number, label = 'out'): GPUBuffer {
    return this.mm.allocate(label, 'scratch', Math.max(4, n * 4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
  }

  /** Execute ops once and read back `outBuf` (n words). Releases all buffers. */
  private async runAndRead(ops: KernelDispatch[], step: StepInfo, outBuf: GPUBuffer, n: number): Promise<ArrayBuffer> {
    const device = this.runtime.device;
    const staging = this.mm.allocate('staging', 'staging', Math.max(4, n * 4), GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    try {
      await this.runtime.checked('kernel run', () => {
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        encodeDispatches(pass, ops, step);
        pass.end();
        enc.copyBufferToBuffer(outBuf, 0, staging, 0, Math.max(4, n * 4));
        device.queue.submit([enc.finish()]);
      });
      await staging.mapAsync(GPUMapMode.READ);
      return staging.getMappedRange().slice(0, n * 4);
    } finally {
      if (staging.mapState === 'mapped') staging.unmap();
      this.mm.releaseAll();
    }
  }

  /** Time `iters` executions of ops (after `warmup`). Releases all buffers afterwards. */
  async time(ops: KernelDispatch[], step: StepInfo, warmup = 3, iters = 10): Promise<TimedRun> {
    const device = this.runtime.device;
    const samplesGpu: number[] = [];
    const samplesWall: number[] = [];
    try {
      for (let i = 0; i < warmup + iters; i++) {
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass({ timestampWrites: this.timer?.passWrites('bench') });
        encodeDispatches(pass, ops, step);
        pass.end();
        this.timer?.resolve(enc);
        const t0 = performance.now();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const wall = performance.now() - t0;
        const g = this.timer ? (await this.timer.read())[0]?.ms : undefined;
        if (i >= warmup) {
          samplesWall.push(wall);
          if (g !== undefined) samplesGpu.push(g);
        }
      }
      return { wallMs: median(samplesWall), gpuMs: samplesGpu.length ? median(samplesGpu) : undefined, samplesGpu, samplesWall };
    } finally {
      this.mm.releaseAll();
    }
  }

  // ---------------------------------------------------------------- kernels
  async buildMatmul(
    a: Float32Array, w: Float32Array, M: number, K: number, N: number,
    o: { kind: MatmulKind; transposeB?: boolean; format?: WeightFormat; bias?: Float32Array; gelu?: boolean; residual?: Float32Array; tiled?: TiledConfig; matvec?: MatvecConfig },
  ): Promise<{ ops: KernelDispatch[]; step: StepInfo; out: GPUBuffer }> {
    const step = { rows: M, pos0: 0, total: M };
    const ctx = this.newCtx(step);
    const tb = !!o.transposeB;
    const W = uploadMatrixF32Data(this.mm, 'W', w, tb ? N : K, tb ? K : N, o.format ?? 'f32', tb ? 'row' : 'col');
    const out = this.output(M * N);
    const op = await matmulKernel(ctx, {
      label: 'matmul', kind: o.kind, A: this.input(a, 'A'), W, C: out, K, N, transposeB: tb,
      bias: o.bias && this.input(o.bias, 'bias'), gelu: o.gelu, residual: o.residual && this.input(o.residual, 'res'), tiled: o.tiled, matvec: o.matvec,
    });
    return { ops: [op], step, out };
  }

  async matmul(...args: Parameters<KernelRunner['buildMatmul']>): Promise<Float32Array> {
    const { ops, step, out } = await this.buildMatmul(...args);
    return new Float32Array(await this.runAndRead(ops, step, out, args[2] * args[4]));
  }

  async layerNorm(x: Float32Array, gamma: Float32Array, beta: Float32Array, rows: number, D: number, eps: number, lastRowOnly = false): Promise<Float32Array> {
    const step = { rows, pos0: 0, total: rows };
    const ctx = this.newCtx(step);
    const nOut = lastRowOnly ? D : rows * D;
    const out = this.output(nOut);
    const op = await layerNormKernel(ctx, { label: 'ln', X: this.input(x), gamma: this.input(gamma), beta: this.input(beta), Y: out, D, eps, lastRowOnly });
    return new Float32Array(await this.runAndRead([op], step, out, nOut));
  }

  async elementwise(op: ElementwiseOp, a: Float32Array, rows: number, cols: number, b?: Float32Array, scalar?: number): Promise<Float32Array> {
    const step = { rows, pos0: 0, total: rows };
    const ctx = this.newCtx(step);
    const out = this.output(rows * cols);
    const k = await elementwiseKernel(ctx, { label: op, op, A: this.input(a), B: b && this.input(b, 'B'), C: out, cols, scalar });
    return new Float32Array(await this.runAndRead([k], step, out, rows * cols));
  }

  async softmax(x: Float32Array, rows: number, cols: number): Promise<Float32Array> {
    const step = { rows, pos0: 0, total: rows };
    const ctx = this.newCtx(step);
    const buf = this.output(rows * cols);
    this.runtime.device.queue.writeBuffer(buf, 0, x);
    const k = await softmaxKernel(ctx, { label: 'softmax', X: buf, rows, cols });
    return new Float32Array(await this.runAndRead([k], step, buf, rows * cols));
  }

  async embedding(tokens: number[], wte: Float32Array, wpe: Float32Array, V: number, D: number, pos0: number, format: WeightFormat = 'f32'): Promise<Float32Array> {
    const step = { rows: tokens.length, pos0, total: pos0 + tokens.length };
    const ctx = this.newCtx(step);
    const out = this.output(tokens.length * D);
    const k = await embeddingKernel(ctx, {
      label: 'embed', tokens: this.input(Uint32Array.from(tokens)), wte: uploadMatrixF32Data(this.mm, 'wte', wte, V, D, format, 'row'), wpe: this.input(wpe), X: out, D, V,
    });
    return new Float32Array(await this.runAndRead([k], step, out, tokens.length * D));
  }

  /**
   * Attention over a KV cache. qkv: [rows, 3D] (q | k | v) for the new rows; prevK/prevV: [H, pos0, hd]
   * cache contents for earlier positions. Runs kv_append then the attention kernel(s).
   */
  async buildAttention(qkv: Float32Array, prevK: Float32Array, prevV: Float32Array, rows: number, pos0: number, H: number, hd: number, ctxLen: number, mode: 'fused' | 'unfused') {
    const D = H * hd;
    const step = { rows, pos0, total: pos0 + rows };
    const ctx = this.newCtx(step);
    const kc = new Float32Array(H * ctxLen * hd);
    const vc = new Float32Array(H * ctxLen * hd);
    for (let h = 0; h < H; h++) {
      kc.set(prevK.subarray(h * pos0 * hd, (h + 1) * pos0 * hd), h * ctxLen * hd);
      vc.set(prevV.subarray(h * pos0 * hd, (h + 1) * pos0 * hd), h * ctxLen * hd);
    }
    const Kc = this.input(kc, 'Kc');
    const Vc = this.input(vc, 'Vc');
    const QKV = this.input(qkv, 'qkv');
    const out = this.output(rows * D);
    const dims = { D, H, hd, ctx: ctxLen };
    const ops = [await kvAppendKernel(ctx, { label: 'kv', QKV, Kc, Vc, dims })];
    if (mode === 'fused') ops.push(await fusedAttentionKernel(ctx, { label: 'attn', QKV, Kc, Vc, Out: out, dims }));
    else {
      const Scores = this.output(H * ctxLen * ctxLen, 'scores');
      ops.push(...(await unfusedAttentionKernels(ctx, { label: 'attn', QKV, Kc, Vc, Scores, Out: out, dims })));
    }
    return { ops, step, out, n: rows * D };
  }

  async attention(...args: Parameters<KernelRunner['buildAttention']>): Promise<Float32Array> {
    const { ops, step, out, n } = await this.buildAttention(...args);
    return new Float32Array(await this.runAndRead(ops, step, out, n));
  }

  async argmax(logits: Float32Array): Promise<{ index: number; value: number }> {
    const step = { rows: 1, pos0: 0, total: 1 };
    const ctx = this.newCtx(step);
    const out = this.output(2);
    const k = await argmaxKernel(ctx, { label: 'argmax', logits: this.input(logits), out, V: logits.length });
    const buf = await this.runAndRead([k], step, out, 2);
    return { index: new Uint32Array(buf)[0], value: new Float32Array(buf)[1] };
  }

  async topk(logits: Float32Array, k: number, penaltyIds: number[] = [], penalty = 1): Promise<{ ids: number[]; values: number[] }> {
    const step = { rows: 1, pos0: 0, total: 1 };
    const ctx = this.newCtx(step);
    const lg = this.output(logits.length, 'logits');
    this.runtime.device.queue.writeBuffer(lg, 0, logits);
    const out = this.output(2 * k);
    const ops: KernelDispatch[] = [];
    if (penaltyIds.length) {
      const params = uniformBuffer(ctx, 'pen', [penaltyIds.length, { f: penalty }, 0, 0]);
      ops.push(await penaltyKernel(ctx, { label: 'penalty', ids: this.input(Uint32Array.from(penaltyIds)), logits: lg, params, count: () => penaltyIds.length }));
    }
    ops.push(await topkKernel(ctx, { label: 'topk', logits: lg, scratch: this.output(logits.length, 'scratch'), out, params: uniformBuffer(ctx, 'topk', [logits.length, k, 0, 0]) }));
    const buf = await this.runAndRead(ops, step, out, 2 * k);
    const u = new Uint32Array(buf);
    const f = new Float32Array(buf);
    return { ids: Array.from({ length: k }, (_, i) => u[2 * i]), values: Array.from({ length: k }, (_, i) => f[2 * i + 1]) };
  }

  destroy(): void {
    this.mm.releaseAll();
    this.timer?.destroy();
  }
}
