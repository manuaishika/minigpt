/**
 * Kernel autotuner. Workgroup shapes that are fast on one GPU can be slow on
 * another (e.g. reduction-heavy layouts are expensive on software adapters,
 * cheap on GPUs with fast shared memory), so instead of hard-coding the
 * configuration for a particular laptop we *measure* candidates on the actual
 * device, on the actual matrix shapes of the loaded model, and pick the
 * fastest. Results are cached per adapter + model shape + weight format.
 *
 * Timing uses timestamp queries when available, otherwise wall time
 * (submit -> onSubmittedWorkDone); the source is recorded in the result.
 */
import type { ModelConfig } from '../../core/config/modelConfig';
import { KernelRunner } from '../kernels/kernelRunner';
import { DEFAULT_MATVEC, DEFAULT_MATVEC_BT, DEFAULT_TILED, type MatmulKind, type MatvecConfig, type TiledConfig } from '../kernels/kernels';
import type { WeightFormat } from '../pipelines/shaderTemplate';
import type { GpuRuntime } from '../runtime/gpuRuntime';

export const MATVEC_CANDIDATES: MatvecConfig[] = [{ WG_X: 64, WG_Y: 4 }, { WG_X: 32, WG_Y: 8 }, { WG_X: 128, WG_Y: 2 }, { WG_X: 256, WG_Y: 1 }, { WG_X: 64, WG_Y: 1 }, { WG_X: 16, WG_Y: 16 }];
export const MATVEC_BT_CANDIDATES: MatvecConfig[] = [{ WG_X: 32, WG_Y: 8 }, { WG_X: 64, WG_Y: 4 }, { WG_X: 16, WG_Y: 16 }, { WG_X: 8, WG_Y: 32 }, { WG_X: 4, WG_Y: 64 }, { WG_X: 1, WG_Y: 256 }, { WG_X: 1, WG_Y: 64 }];
export const TILED_CANDIDATES: TiledConfig[] = [
  { WG_X: 16, WG_Y: 16, TM: 4, TN: 4, BK: 16 },
  { WG_X: 16, WG_Y: 16, TM: 2, TN: 2, BK: 16 },
  { WG_X: 8, WG_Y: 8, TM: 4, TN: 4, BK: 16 },
  { WG_X: 16, WG_Y: 8, TM: 4, TN: 4, BK: 8 },
  { WG_X: 16, WG_Y: 16, TM: 1, TN: 1, BK: 16 },
];

export interface TuneMeasurement {
  kind: MatmulKind;
  config: string;
  ms: number;
}

export interface TuneResult {
  /** Which kernel family wins per role (the naive kernel is always a candidate). */
  kernels: { decode: 'matvec' | 'naive'; lmHead: 'matvecBT' | 'naive'; prefill: 'tiled' | 'naive' };
  matvec: MatvecConfig;
  matvecBT: MatvecConfig;
  tiled: TiledConfig;
  timing: 'gpu-timestamp' | 'wall';
  measurements: TuneMeasurement[];
  key: string;
  at: string;
  fromCache: boolean;
}

function rand(n: number, seed: number): Float32Array {
  let s = seed;
  return Float32Array.from({ length: n }, () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32 - 0.5) * 0.1);
}

export function tuneKey(runtime: GpuRuntime, c: ModelConfig, format: WeightFormat): string {
  const a = runtime.report.adapter;
  return `iris-autotune-v2|${a?.vendor}|${a?.architecture}|${a?.device}|${a?.description}|${format}|${c.dModel}x${c.dFF}x${c.vocabSize}`;
}

function readCache(key: string): TuneResult | null {
  try {
    const raw = localStorage.getItem(key);
    return raw ? { ...(JSON.parse(raw) as TuneResult), fromCache: true } : null;
  } catch {
    return null;
  }
}

/** Cached result for this adapter / model shape / format, if any (no measurement). */
export function cachedTune(runtime: GpuRuntime, c: ModelConfig, format: WeightFormat): TuneResult | null {
  return readCache(tuneKey(runtime, c, format));
}

export async function autotune(
  runtime: GpuRuntime,
  c: ModelConfig,
  format: WeightFormat,
  opts: { useCache?: boolean; iters?: number; onProgress?: (msg: string) => void; onStep?: (done: number, total: number) => void } = {},
): Promise<TuneResult> {
  const key = tuneKey(runtime, c, format);
  if (opts.useCache !== false) {
    const hit = readCache(key);
    if (hit) return hit;
  }
  const runner = new KernelRunner(runtime);
  let done = 0;
  const totalSteps = MATVEC_CANDIDATES.length + MATVEC_BT_CANDIDATES.length + TILED_CANDIDATES.length + 3;
  const iters = opts.iters ?? 6;
  const timing: TuneResult['timing'] = runtime.has('timestamp-query') ? 'gpu-timestamp' : 'wall';
  const measurements: TuneMeasurement[] = [];
  const D = c.dModel;
  const F = c.dFF;
  const V = c.vocabSize;

  async function score(kind: MatmulKind, cfg: MatvecConfig | TiledConfig, shapes: [number, number, number][], tb: boolean): Promise<number> {
    let total = 0;
    for (const [M, K, N] of shapes) {
      const { ops, step } = await runner.buildMatmul(rand(M * K, 1), rand(K * N, 2), M, K, N, {
        kind, transposeB: tb, format, matvec: kind === 'tiled' ? undefined : (cfg as MatvecConfig), tiled: kind === 'tiled' ? (cfg as TiledConfig) : undefined,
      });
      const t = await runner.time(ops, step, 2, iters);
      total += timing === 'gpu-timestamp' && t.gpuMs !== undefined ? t.gpuMs : t.wallMs;
    }
    measurements.push({ kind, config: JSON.stringify(cfg), ms: total });
    opts.onStep?.(++done, totalSteps);
    return total;
  }

  async function best<T extends MatvecConfig | TiledConfig>(kind: MatmulKind, cands: T[], shapes: [number, number, number][], tb: boolean, fallback: T): Promise<{ cfg: T; ms: number }> {
    let bestCfg = fallback;
    let bestMs = Infinity;
    for (const cand of cands) {
      try {
        const ms = await score(kind, cand, shapes, tb);
        if (ms < bestMs) {
          bestMs = ms;
          bestCfg = cand;
        }
      } catch (e) {
        opts.onProgress?.(`${kind} ${JSON.stringify(cand)} rejected: ${(e as Error).message}`);
      }
    }
    opts.onProgress?.(`${kind}: best ${JSON.stringify(bestCfg)} (${bestMs.toFixed(3)} ms over ${shapes.length} shapes)`);
    return { cfg: bestCfg, ms: bestMs };
  }

  try {
    const lim = runtime.device.limits.maxComputeInvocationsPerWorkgroup;
    const ok = (x: MatvecConfig | TiledConfig) => x.WG_X * x.WG_Y <= lim;
    const decodeShapes: [number, number, number][] = [[1, D, 3 * D], [1, D, D], [1, D, F], [1, F, D]];
    const M = Math.min(64, c.contextLength);
    const prefillShapes: [number, number, number][] = [[M, D, 3 * D], [M, D, F], [M, F, D]];
    const matvec = await best('matvec', MATVEC_CANDIDATES.filter(ok), decodeShapes, false, DEFAULT_MATVEC);
    const naiveDecode = await score('naive', { WG_X: 16, WG_Y: 16 }, decodeShapes, false);
    const matvecBT = await best('matvecBT', MATVEC_BT_CANDIDATES.filter(ok), [[1, D, V]], true, DEFAULT_MATVEC_BT);
    const naiveHead = await score('naive', { WG_X: 16, WG_Y: 16 }, [[1, D, V]], true);
    const tiled = await best('tiled', TILED_CANDIDATES.filter(ok), prefillShapes, false, DEFAULT_TILED);
    const naivePrefill = await score('naive', { WG_X: 16, WG_Y: 16 }, prefillShapes, false);
    const kernels: TuneResult['kernels'] = {
      decode: naiveDecode < matvec.ms ? 'naive' : 'matvec',
      lmHead: naiveHead < matvecBT.ms ? 'naive' : 'matvecBT',
      prefill: naivePrefill < tiled.ms ? 'naive' : 'tiled',
    };
    opts.onProgress?.(`kernel families: ${JSON.stringify(kernels)}`);
    const result: TuneResult = { kernels, matvec: matvec.cfg, matvecBT: matvecBT.cfg, tiled: tiled.cfg, timing, measurements, key, at: new Date().toISOString(), fromCache: false };
    try {
      localStorage.setItem(key, JSON.stringify(result));
    } catch {
      /* storage unavailable: result still used for this session */
    }
    return result;
  } finally {
    runner.destroy();
  }
}
