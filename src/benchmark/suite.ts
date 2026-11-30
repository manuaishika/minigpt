/**
 * Benchmark suite. Methodology (also in docs/BENCHMARKING.md):
 *  - every measurement has warm-up iterations that are discarded;
 *  - repeated measurements are summarised (median, mean, p95 if n >= 20, std);
 *  - GPU kernel time comes from timestamp queries when the device supports
 *    them; wall time (submit -> onSubmittedWorkDone / readback) is always
 *    reported separately and labelled as wall time;
 *  - CPU timings use performance.now() around the synchronous computation;
 *  - all numbers are measured at run time; nothing is estimated or hard-coded.
 */
import * as ops from '../cpu/reference/ops';
import { CpuEngine } from '../cpu/reference/cpuEngine';
import { createRng } from '../core/generation/sampling';
import type { InferenceEngine } from '../core/engine';
import type { LoadedModel } from '../core/model/modelFormat';
import { KernelRunner } from '../gpu/kernels/kernelRunner';
import type { MatmulKind, TiledConfig } from '../gpu/kernels/kernels';
import { BASELINE_OPTIONS, GpuEngine, type GpuEngineOptions } from '../gpu/model/gpuEngine';
import type { GpuRuntime } from '../gpu/runtime/gpuRuntime';
import { autotune } from '../gpu/tuning/autotune';
import { type Stats, summarize } from './stats';

export interface BenchResult {
  suite: 'matmul' | 'attention' | 'model' | 'kernel-profile';
  name: string;
  backend: string;
  params: Record<string, string | number | boolean>;
  wall: Stats;
  gpu?: Stats;
  derived?: Record<string, number>;
}

export interface BenchmarkReport {
  generatedAt: string;
  methodology: string;
  device: { adapter?: unknown; enabledFeatures: string[]; userAgent: string; timestampQueries: boolean };
  model: { name: string; parameterCount: number; config: unknown };
  results: BenchResult[];
}

export interface SuiteOptions {
  quick?: boolean;
  suites?: BenchResult['suite'][];
  onProgress?: (msg: string) => void;
  signal?: AbortSignal;
}

function randn(n: number, seed: number, scale = 1): Float32Array {
  const r = createRng(seed);
  return Float32Array.from({ length: n }, () => (r() * 2 - 1) * scale);
}

function timeCpu(fn: () => void, warmup: number, iters: number, maxMs = 3000): number[] {
  for (let i = 0; i < warmup; i++) fn();
  const out: number[] = [];
  const start = performance.now();
  for (let i = 0; i < iters; i++) {
    const t = performance.now();
    fn();
    out.push(performance.now() - t);
    if (performance.now() - start > maxMs && out.length >= 3) break;
  }
  return out;
}

const TILED_VARIANTS: TiledConfig[] = [
  { WG_X: 16, WG_Y: 16, TM: 1, TN: 1, BK: 16 },
  { WG_X: 8, WG_Y: 8, TM: 4, TN: 4, BK: 16 },
  { WG_X: 16, WG_Y: 16, TM: 2, TN: 2, BK: 16 },
  { WG_X: 16, WG_Y: 16, TM: 4, TN: 4, BK: 16 },
  { WG_X: 16, WG_Y: 8, TM: 4, TN: 4, BK: 8 },
];
const MATVEC_BT_VARIANTS = [{ WG_X: 32, WG_Y: 8 }, { WG_X: 64, WG_Y: 4 }, { WG_X: 16, WG_Y: 16 }, { WG_X: 8, WG_Y: 32 }];
const MATVEC_VARIANTS = [{ WG_X: 64, WG_Y: 4 }, { WG_X: 32, WG_Y: 8 }, { WG_X: 128, WG_Y: 2 }, { WG_X: 256, WG_Y: 1 }];

async function matmulSuite(runtime: GpuRuntime, o: SuiteOptions, out: BenchResult[]): Promise<void> {
  const runner = new KernelRunner(runtime);
  const it = o.quick ? 5 : 20;
  const wu = o.quick ? 2 : 5;
  const shapes: { M: number; K: number; N: number; tb?: boolean; tag: string }[] = [
    { M: 1, K: 256, N: 768, tag: 'decode qkv (tiny)' },
    { M: 1, K: 1024, N: 256, tag: 'decode mlp.c_proj (tiny)' },
    { M: 1, K: 256, N: 8192, tb: true, tag: 'decode lm_head (tiny)' },
    { M: 128, K: 256, N: 1024, tag: 'prefill mlp.c_fc 128 tok (tiny)' },
    { M: 256, K: 768, N: 768, tag: 'square-ish 256x768x768' },
  ];
  for (const s of shapes) {
    if (o.signal?.aborted) return;
    const a = randn(s.M * s.K, 1);
    const w = randn(s.K * s.N, 2, 0.05);
    const flops = 2 * s.M * s.K * s.N;
    const cpu = summarize(timeCpu(() => ops.matmul(a, w, s.M, s.K, s.N, !!s.tb), 1, o.quick ? 3 : 10));
    out.push({ suite: 'matmul', name: s.tag, backend: 'cpu', params: { ...s, kernel: 'cpu-reference' }, wall: cpu, derived: { gflops: flops / (cpu.median * 1e6) } });
    o.onProgress?.(`matmul ${s.tag}: cpu ${cpu.median.toFixed(2)} ms`);
    const variants: { kind: MatmulKind; cfg?: object; label: string }[] = [{ kind: 'naive', label: 'naive' }];
    if (s.M === 1) {
      if (s.tb) MATVEC_BT_VARIANTS.forEach((v) => variants.push({ kind: 'matvecBT', cfg: v, label: `matvecBT ${v.WG_X}x${v.WG_Y}` }));
      else MATVEC_VARIANTS.forEach((v) => variants.push({ kind: 'matvec', cfg: v, label: `matvec ${v.WG_X}x${v.WG_Y}` }));
    }
    TILED_VARIANTS.forEach((t) => variants.push({ kind: 'tiled', cfg: t, label: `tiled ${t.WG_X}x${t.WG_Y} r${t.TM}x${t.TN} bk${t.BK}` }));
    const seen = new Set<string>();
    for (const v of variants) {
      if (seen.has(v.label)) continue;
      seen.add(v.label);
      for (const format of o.quick ? (['f32'] as const) : (['f32', 'f16', 'int8'] as const)) {
        if (format !== 'f32' && v.kind === 'naive') continue;
        const { ops: d, step } = await runner.buildMatmul(a, w, s.M, s.K, s.N, {
          kind: v.kind, transposeB: !!s.tb, format,
          tiled: v.kind === 'tiled' ? (v.cfg as TiledConfig) : undefined, matvec: v.kind.startsWith('matvec') ? (v.cfg as { WG_X: number; WG_Y: number }) : undefined,
        });
        const t = await runner.time(d, step, wu, it);
        const gpu = t.samplesGpu.length ? summarize(t.samplesGpu) : undefined;
        out.push({
          suite: 'matmul', name: s.tag, backend: 'webgpu', params: { ...s, kernel: v.label, weights: format }, wall: summarize(t.samplesWall), gpu,
          derived: gpu ? { gflops: flops / (gpu.median * 1e6) } : { gflopsWall: flops / (summarize(t.samplesWall).median * 1e6) },
        });
      }
    }
    o.onProgress?.(`matmul ${s.tag}: ${variants.length} GPU variants measured`);
  }
  runner.destroy();
}

async function attentionSuite(runtime: GpuRuntime, o: SuiteOptions, out: BenchResult[]): Promise<void> {
  const runner = new KernelRunner(runtime);
  const [H, hd, ctxLen] = [4, 64, 256];
  for (const { rows, pos0 } of [{ rows: 1, pos0: 255 }, { rows: 128, pos0: 0 }, { rows: 1, pos0: 63 }]) {
    if (o.signal?.aborted) return;
    const D = H * hd;
    const qkv = randn(rows * 3 * D, 3);
    const pk = randn(H * pos0 * hd, 4);
    const pv = randn(H * pos0 * hd, 5);
    const cpu = summarize(timeCpu(() => {
      for (let h = 0; h < H; h++) ops.attentionHead(qkv.subarray(0, rows * hd), pk.length ? pk : qkv, pv.length ? pv : qkv, rows, hd, 0);
    }, 1, o.quick ? 3 : 10));
    out.push({ suite: 'attention', name: `rows=${rows} keys=${pos0 + rows}`, backend: 'cpu', params: { H, hd, rows, pos0 }, wall: cpu });
    for (const mode of ['fused', 'unfused'] as const) {
      const b = await runner.buildAttention(qkv, pk, pv, rows, pos0, H, hd, ctxLen, mode);
      const t = await runner.time(b.ops, b.step, o.quick ? 2 : 5, o.quick ? 5 : 20);
      out.push({ suite: 'attention', name: `rows=${rows} keys=${pos0 + rows}`, backend: 'webgpu', params: { H, hd, rows, pos0, kernel: mode, includesKvAppend: true }, wall: summarize(t.samplesWall), gpu: t.samplesGpu.length ? summarize(t.samplesGpu) : undefined });
    }
    o.onProgress?.(`attention rows=${rows} pos0=${pos0} measured`);
  }
  runner.destroy();
}

interface EngineCase {
  name: string;
  make: () => Promise<InferenceEngine>;
}

async function measureEngine(e: InferenceEngine, name: string, model: LoadedModel, o: SuiteOptions, out: BenchResult[]): Promise<void> {
  const c = model.config;
  const rng = createRng(7);
  const toks = Array.from({ length: c.contextLength }, () => Math.floor(rng() * (c.vocabSize - 1)));
  const isCpu = e.backend === 'cpu';
  const reps = o.quick ? 3 : isCpu ? 5 : 10;
  const base = { model: model.manifest.name, engine: name };

  for (const n of o.quick ? [64] : [32, 128, Math.min(255, c.contextLength - 1)]) {
    const wall: number[] = [];
    const gpu: number[] = [];
    for (let i = 0; i < reps + 1; i++) {
      e.reset();
      const r = await e.forward(toks.slice(0, n), { kind: 'argmax' });
      if (i === 0) continue; // warm-up
      wall.push(r.timings.wallMs);
      if (r.timings.gpuMs !== undefined) gpu.push(r.timings.gpuMs);
    }
    const ws = summarize(wall);
    out.push({ suite: 'model', name: `prefill ${n} tokens`, backend: e.backend, params: { ...base, tokens: n }, wall: ws, gpu: gpu.length ? summarize(gpu) : undefined, derived: { prefillTokensPerSecond: (n / ws.median) * 1000 } });
    o.onProgress?.(`${name}: prefill ${n} = ${ws.median.toFixed(1)} ms`);
  }

  // Decode with KV cache: prefill 128, then time single-token steps.
  const pre = Math.min(128, c.contextLength - 40);
  const steps = o.quick ? 8 : isCpu ? 16 : 32;
  e.reset();
  await e.forward(toks.slice(0, pre), { kind: 'argmax' });
  const wall: number[] = [];
  const gpu: number[] = [];
  const readback: number[] = [];
  for (let i = 0; i < steps + 2; i++) {
    const r = await e.forward([toks[pre + i]], { kind: 'argmax' });
    if (i < 2) continue;
    wall.push(r.timings.wallMs);
    if (r.timings.gpuMs !== undefined) gpu.push(r.timings.gpuMs);
    if (r.timings.readbackMs !== undefined) readback.push(r.timings.readbackMs);
  }
  const ws = summarize(wall);
  out.push({
    suite: 'model', name: `decode (KV cache) @ position ${pre}`, backend: e.backend, params: { ...base, kvCache: true, position: pre }, wall: ws, gpu: gpu.length ? summarize(gpu) : undefined,
    derived: { tokensPerSecond: 1000 / ws.median, ...(readback.length ? { readbackWaitMedianMs: summarize(readback).median } : {}), memoryMiB: e.memory().totalBytes / 2 ** 20, kvCacheMiB: e.memory().kvCacheBytes / 2 ** 20 },
  });
  o.onProgress?.(`${name}: decode = ${ws.median.toFixed(2)} ms/token (${(1000 / ws.median).toFixed(1)} tok/s)`);

  // Decode without KV cache: every token recomputes the full prefix.
  const nc: number[] = [];
  const ncGpu: number[] = [];
  for (let i = 0; i < (o.quick ? 3 : 6) + 1; i++) {
    e.reset();
    const r = await e.forward(toks.slice(0, pre + 1), { kind: 'argmax' });
    if (i === 0) continue;
    nc.push(r.timings.wallMs);
    if (r.timings.gpuMs !== undefined) ncGpu.push(r.timings.gpuMs);
  }
  const ns = summarize(nc);
  out.push({ suite: 'model', name: `decode (no KV cache, recompute ${pre + 1} tokens)`, backend: e.backend, params: { ...base, kvCache: false, position: pre }, wall: ns, gpu: ncGpu.length ? summarize(ncGpu) : undefined, derived: { tokensPerSecond: 1000 / ns.median, kvCacheSpeedup: ns.median / ws.median } });
}

export async function runBenchmarkSuite(runtime: GpuRuntime | null, model: LoadedModel, o: SuiteOptions = {}): Promise<BenchmarkReport> {
  const results: BenchResult[] = [];
  const suites = new Set(o.suites ?? ['matmul', 'attention', 'model', 'kernel-profile']);
  if (runtime && suites.has('matmul')) await matmulSuite(runtime, o, results);
  if (runtime && suites.has('attention')) await attentionSuite(runtime, o, results);
  if (suites.has('model')) {
    const cases: EngineCase[] = [{ name: 'cpu-reference', make: async () => new CpuEngine(model) }];
    if (runtime) {
      const gpuCase = (name: string, opts: Partial<GpuEngineOptions>): EngineCase => ({ name, make: () => GpuEngine.create(runtime, model, opts) });
      cases.push(gpuCase('gpu-baseline-f32 (naive, unfused)', BASELINE_OPTIONS), gpuCase('gpu-optimized-f32 (default configs)', {}));
      cases.push({
        name: 'gpu-autotuned-f32',
        make: async () => {
          const t = await autotune(runtime, model.config, 'f32', { useCache: false, onProgress: (m) => o.onProgress?.(`autotune: ${m}`) });
          return GpuEngine.create(runtime, model, { matvec: t.matvec, matvecBT: t.matvecBT, tiled: t.tiled, autoKernels: t.kernels });
        },
      });
      if (!o.quick) {
        cases.push(gpuCase('gpu-optimized-f16', { weightFormat: 'f16' }), gpuCase('gpu-optimized-int8', { weightFormat: 'int8' }));
        if (runtime.has('shader-f16')) cases.push(gpuCase('gpu-optimized-f16native', { weightFormat: 'f16native' }));
        if (runtime.has('subgroups')) cases.push(gpuCase('gpu-optimized-f32-subgroups', { useSubgroups: true }));
      }
    }
    for (const c of cases) {
      if (o.signal?.aborted) break;
      const e = await c.make();
      try {
        await measureEngine(e, c.name, model, o, results);
      } finally {
        e.dispose();
      }
    }
  }
  if (runtime && suites.has('kernel-profile') && runtime.has('timestamp-query')) {
    const e = await GpuEngine.create(runtime, model, { profileKernels: true });
    try {
      await e.forward(Array.from({ length: 128 }, (_, i) => i % model.config.vocabSize), { kind: 'argmax' });
      const per = new Map<string, number[]>();
      for (let i = 0; i < (o.quick ? 4 : 12); i++) {
        await e.forward([i + 1], { kind: 'argmax' });
        if (i < 2) continue;
        const byCat = new Map<string, number>();
        for (const t of e.lastKernelTimings) byCat.set(t.category, (byCat.get(t.category) ?? 0) + t.ms);
        for (const [k, v] of byCat) per.set(k, [...(per.get(k) ?? []), v]);
      }
      for (const [cat, samples] of per) {
        results.push({ suite: 'kernel-profile', name: `decode step: ${cat}`, backend: 'webgpu', params: { engine: 'gpu-optimized-f32', note: 'one compute pass per dispatch; timestamps may be quantized by the browser' }, wall: summarize([]), gpu: summarize(samples) });
      }
    } finally {
      e.dispose();
    }
  }
  return {
    generatedAt: new Date().toISOString(),
    methodology: 'warm-up iterations discarded; median/mean/p95(n>=20)/std reported; gpu = timestamp-query time (if supported), wall = host-measured time incl. submit/readback',
    device: {
      adapter: runtime?.report.adapter ?? null,
      enabledFeatures: runtime?.report.enabledFeatures ?? [],
      userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
      timestampQueries: !!runtime?.has('timestamp-query'),
    },
    model: { name: model.manifest.name, parameterCount: model.manifest.parameterCount, config: model.config },
    results,
  };
}

export function reportToCsv(r: BenchmarkReport): string {
  const header = ['suite', 'name', 'backend', 'params', 'wall_n', 'wall_median_ms', 'wall_mean_ms', 'wall_p95_ms', 'wall_std_ms', 'gpu_n', 'gpu_median_ms', 'gpu_mean_ms', 'gpu_p95_ms', 'gpu_std_ms', 'derived'];
  const f = (v: number | null | undefined) => (v === null || v === undefined || Number.isNaN(v) ? '' : v.toFixed(4));
  const q = (s: string) => `"${s.replaceAll('"', '""')}"`;
  const rows = r.results.map((x) =>
    [x.suite, q(x.name), x.backend, q(JSON.stringify(x.params)), x.wall.n, f(x.wall.median), f(x.wall.mean), f(x.wall.p95), f(x.wall.std),
      x.gpu?.n ?? '', f(x.gpu?.median), f(x.gpu?.mean), f(x.gpu?.p95), f(x.gpu?.std), q(JSON.stringify(x.derived ?? {}))].join(','),
  );
  return [header.join(','), ...rows].join('\n');
}
