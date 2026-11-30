/**
 * GPU numerical self-test: every kernel and the full model are compared with
 * CPU references (src/cpu/reference, itself validated against NumPy). Runs in
 * the browser: from the Hardware tab of the app (on the user's real GPU) and
 * from Playwright (tests/browser/gpu.spec.ts).
 *
 * Tolerances (max |gpu - ref| <= atol + rtol * |ref|):
 *   f32 kernels        atol 1e-4..2e-4, rtol 1e-4   (summation-order differences only)
 *   f16 weights        compared with the CPU on the *same f16-rounded* weights: atol 2e-4
 *                      and with the original f32 weights: atol 2e-2 (documents rounding error)
 *   int8 weights       compared with CPU on dequantized weights: atol 2e-4
 *   model logits f32   atol 2e-4 (NumPy float64 oracle; reduced-precision runs vs CPU on the same rounded weights)
 */
import * as ops from '../../cpu/reference/ops';
import { CpuEngine } from '../../cpu/reference/cpuEngine';
import { createRng } from '../../core/generation/sampling';
import { LoadedModel, f32ToHalfArray, halfToFloat, loadModelFromUrl } from '../../core/model/modelFormat';
import { GpuEngine, type GpuEngineOptions, BASELINE_OPTIONS } from '../model/gpuEngine';
import { dequantizeInt8, quantizeInt8 } from '../model/weights';
import { KernelRunner } from '../kernels/kernelRunner';
import { MATVEC_BT_CANDIDATES, MATVEC_CANDIDATES, TILED_CANDIDATES } from '../tuning/autotune';
import type { GpuRuntime } from '../runtime/gpuRuntime';

export interface SelfTestResult {
  name: string;
  status: 'pass' | 'fail' | 'unsupported';
  maxError?: number;
  tolerance?: string;
  details?: string;
  ms: number;
}

export interface SelfTestCase {
  name: string;
  group: string;
  requires?: string[];
  run(ctx: SelfTestContext): Promise<{ maxError?: number; tolerance?: string; details?: string; passed: boolean }>;
}

export interface SelfTestContext {
  runtime: GpuRuntime;
  runner: KernelRunner;
  baseUrl: string;
}

function randn(n: number, seed: number, scale = 1): Float32Array {
  const r = createRng(seed);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(r(), 1e-12);
    const v = r();
    const m = Math.sqrt(-2 * Math.log(u));
    out[i] = m * Math.cos(2 * Math.PI * v) * scale;
    if (i + 1 < n) out[i + 1] = m * Math.sin(2 * Math.PI * v) * scale;
  }
  return out;
}

export function compare(gpu: ArrayLike<number>, ref: ArrayLike<number>, atol: number, rtol = 0): { maxError: number; passed: boolean; tolerance: string; details?: string } {
  if (gpu.length !== ref.length) return { maxError: Infinity, passed: false, tolerance: '', details: `length ${gpu.length} != ${ref.length}` };
  let maxError = 0;
  let worst = -1;
  let passed = true;
  for (let i = 0; i < ref.length; i++) {
    const e = Math.abs(gpu[i] - ref[i]);
    if (!(e <= atol + rtol * Math.abs(ref[i]))) {
      passed = false;
      if (worst < 0) worst = i;
    }
    if (!(e <= maxError)) maxError = e; // NaN propagates as failure
  }
  return {
    maxError, passed, tolerance: `atol=${atol}${rtol ? ` rtol=${rtol}` : ''}`,
    details: passed ? undefined : `first violation at ${worst}: gpu=${gpu[worst]} ref=${ref[worst]}`,
  };
}

const transpose = (w: Float32Array, rows: number, cols: number): Float32Array => {
  const t = new Float32Array(w.length);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) t[c * rows + r] = w[r * cols + c];
  return t;
};

/** CPU reference for matmul + epilogue. */
function refLinear(a: Float32Array, w: Float32Array, M: number, K: number, N: number, tb: boolean, bias?: Float32Array, gelu?: boolean, res?: Float32Array): Float32Array {
  const y = ops.matmul(a, w, M, K, N, tb);
  if (bias) ops.addBias(y, bias, M, N);
  if (gelu) ops.gelu(y, y);
  if (res) ops.add(y, res, y);
  return y;
}

const matmulCases: SelfTestCase[] = [];
{
  const shapes: [number, number, number][] = [[37, 67, 45], [64, 256, 768], [5, 33, 130]];
  const kinds = [
    { kind: 'naive' as const, tb: false },
    { kind: 'naive' as const, tb: true },
    { kind: 'tiled' as const, tb: false },
    { kind: 'tiled' as const, tb: true },
  ];
  for (const [M, K, N] of shapes) {
    for (const k of kinds) {
      matmulCases.push({
        name: `matmul ${k.kind}${k.tb ? ' (B^T)' : ''} ${M}x${K}x${N} +bias+gelu+residual`,
        group: 'matmul',
        async run({ runner }) {
          const a = randn(M * K, 1);
          const w = randn(K * N, 2, 0.2);
          const bias = randn(N, 3);
          const res = randn(M * N, 4);
          const wStored = k.tb ? transpose(w, K, N) : w;
          const gpu = await runner.matmul(a, wStored, M, K, N, { kind: k.kind, transposeB: k.tb, bias, gelu: true, residual: res });
          return compare(gpu, refLinear(a, w, M, K, N, false, bias, true, res), 2e-4, 1e-4);
        },
      });
    }
  }
  for (const cfg of [{ WG_X: 8, WG_Y: 8, TM: 4, TN: 4, BK: 16 }, { WG_X: 16, WG_Y: 16, TM: 2, TN: 2, BK: 8 }, { WG_X: 16, WG_Y: 8, TM: 2, TN: 4, BK: 32 }, { WG_X: 16, WG_Y: 16, TM: 1, TN: 1, BK: 16 }]) {
    matmulCases.push({
      name: `matmul tiled config ${JSON.stringify(cfg)} 70x100x90`,
      group: 'matmul',
      async run({ runner }) {
        const [M, K, N] = [70, 100, 90];
        const a = randn(M * K, 5);
        const w = randn(K * N, 6, 0.2);
        return compare(await runner.matmul(a, w, M, K, N, { kind: 'tiled', tiled: cfg }), ops.matmul(a, w, M, K, N), 2e-4, 1e-4);
      },
    });
  }
  for (const [K, N] of [[256, 768], [1024, 256], [67, 45]]) {
    matmulCases.push({
      name: `matvec ${K}x${N} +bias+residual`,
      group: 'matmul',
      async run({ runner }) {
        const a = randn(K, 7);
        const w = randn(K * N, 8, 0.1);
        const bias = randn(N, 9);
        const res = randn(N, 10);
        return compare(await runner.matmul(a, w, 1, K, N, { kind: 'matvec', bias, residual: res }), refLinear(a, w, 1, K, N, false, bias, false, res), 2e-4, 1e-4);
      },
    });
    matmulCases.push({
      name: `matvecBT (LM head layout) N=${N} K=${K}`,
      group: 'matmul',
      async run({ runner }) {
        const a = randn(K, 11);
        const wt = randn(N * K, 12, 0.1);
        return compare(await runner.matmul(a, wt, 1, K, N, { kind: 'matvecBT', transposeB: true }), ops.matmul(a, wt, 1, K, N, true), 2e-4, 1e-4);
      },
    });
  }
  // Every configuration the autotuner may select must be correct.
  for (const cfg of MATVEC_CANDIDATES) {
    matmulCases.push({
      name: `autotune candidate matvec ${cfg.WG_X}x${cfg.WG_Y} (K=300, N=200)`,
      group: 'matmul',
      async run({ runner }) {
        const a = randn(300, 90);
        const w = randn(300 * 200, 91, 0.1);
        return compare(await runner.matmul(a, w, 1, 300, 200, { kind: 'matvec', matvec: cfg }), ops.matmul(a, w, 1, 300, 200), 2e-4, 1e-4);
      },
    });
  }
  for (const cfg of MATVEC_BT_CANDIDATES) {
    matmulCases.push({
      name: `autotune candidate matvecBT ${cfg.WG_X}x${cfg.WG_Y} (K=200, N=301)`,
      group: 'matmul',
      async run({ runner }) {
        const a = randn(200, 92);
        const wt = randn(301 * 200, 93, 0.1);
        return compare(await runner.matmul(a, wt, 1, 200, 301, { kind: 'matvecBT', transposeB: true, matvec: cfg }), ops.matmul(a, wt, 1, 200, 301, true), 2e-4, 1e-4);
      },
    });
  }
  for (const cfg of TILED_CANDIDATES) {
    matmulCases.push({
      name: `autotune candidate tiled ${JSON.stringify(cfg)} (B^T, 33x70x129)`,
      group: 'matmul',
      async run({ runner }) {
        const [M, K, N] = [33, 70, 129];
        const a = randn(M * K, 94);
        const wt = randn(N * K, 95, 0.1);
        return compare(await runner.matmul(a, wt, M, K, N, { kind: 'tiled', transposeB: true, tiled: cfg }), ops.matmul(a, wt, M, K, N, true), 2e-4, 1e-4);
      },
    });
  }
  matmulCases.push({
    name: 'matvec multi-row (rows=3) 96x50 +gelu',
    group: 'matmul',
    async run({ runner }) {
      const a = randn(3 * 96, 13);
      const w = randn(96 * 50, 14, 0.2);
      return compare(await runner.matmul(a, w, 3, 96, 50, { kind: 'matvec', gelu: true }), refLinear(a, w, 3, 96, 50, false, undefined, true), 2e-4, 1e-4);
    },
  });
}

const precisionCases: SelfTestCase[] = [
  {
    name: 'f16 weights (packed u32) matvec vs CPU on f16-rounded weights',
    group: 'precision',
    async run({ runner }) {
      const [K, N] = [256, 512];
      const a = randn(K, 20);
      const w = randn(K * N, 21, 0.1);
      const wr = Float32Array.from(f32ToHalfArray(w), halfToFloat);
      const gpu = await runner.matmul(a, w, 1, K, N, { kind: 'matvec', format: 'f16' });
      const exact = compare(gpu, ops.matmul(a, wr, 1, K, N), 2e-4, 1e-4);
      const vsF32 = compare(gpu, ops.matmul(a, w, 1, K, N), 2e-2);
      return { ...exact, passed: exact.passed && vsF32.passed, details: `${exact.details ?? ''} max error vs unrounded f32 weights: ${vsF32.maxError.toExponential(2)}` };
    },
  },
  {
    name: 'f16 weights tiled (B^T) vs CPU on f16-rounded weights',
    group: 'precision',
    async run({ runner }) {
      const [M, K, N] = [20, 64, 300];
      const a = randn(M * K, 22);
      const wt = randn(N * K, 23, 0.1);
      const wr = Float32Array.from(f32ToHalfArray(wt), halfToFloat);
      return compare(await runner.matmul(a, wt, M, K, N, { kind: 'tiled', transposeB: true, format: 'f16' }), ops.matmul(a, wr, M, K, N, true), 2e-4, 1e-4);
    },
  },
  {
    name: 'native f16 loads (shader-f16) matvec',
    group: 'precision',
    requires: ['shader-f16'],
    async run({ runner }) {
      const [K, N] = [256, 384];
      const a = randn(K, 24);
      const w = randn(K * N, 25, 0.1);
      const wr = Float32Array.from(f32ToHalfArray(w), halfToFloat);
      return compare(await runner.matmul(a, w, 1, K, N, { kind: 'matvec', format: 'f16native' }), ops.matmul(a, wr, 1, K, N), 2e-4, 1e-4);
    },
  },
  {
    name: 'int8 weights (per-column scales) matvec vs CPU dequantized',
    group: 'precision',
    async run({ runner }) {
      const [K, N] = [256, 257];
      const a = randn(K, 26);
      const w = randn(K * N, 27, 0.1);
      const { q, scales } = quantizeInt8(w, K, N, 'col');
      const gpu = await runner.matmul(a, w, 1, K, N, { kind: 'matvec', format: 'int8' });
      const r = compare(gpu, ops.matmul(a, dequantizeInt8(q, scales, K, N, 'col'), 1, K, N), 2e-4, 1e-4);
      const vsF32 = compare(gpu, ops.matmul(a, w, 1, K, N), Infinity);
      return { ...r, details: `${r.details ?? ''} quantization error vs f32: ${vsF32.maxError.toExponential(2)}` };
    },
  },
  {
    name: 'int8 weights (per-row scales) tiled B^T vs CPU dequantized',
    group: 'precision',
    async run({ runner }) {
      const [M, K, N] = [9, 48, 97];
      const a = randn(M * K, 28);
      const wt = randn(N * K, 29, 0.1);
      const { q, scales } = quantizeInt8(wt, N, K, 'row');
      return compare(await runner.matmul(a, wt, M, K, N, { kind: 'tiled', transposeB: true, format: 'int8' }), ops.matmul(a, dequantizeInt8(q, scales, N, K, 'row'), M, K, N, true), 2e-4, 1e-4);
    },
  },
];

const opCases: SelfTestCase[] = [
  {
    name: 'layernorm (workgroup reduction) 17x300 and last-row-only',
    group: 'ops',
    async run({ runner }) {
      const [R, D] = [17, 300];
      const x = randn(R * D, 30, 3);
      x.forEach((v, i) => (x[i] = v + 5)); // non-zero mean
      const g = randn(D, 31);
      const b = randn(D, 32);
      const ref = ops.layerNorm(x, g, b, R, D, 1e-5);
      runner.reduce = 'workgroup';
      const all = compare(await runner.layerNorm(x, g, b, R, D, 1e-5), ref, 1e-4, 1e-4);
      const last = compare(await runner.layerNorm(x, g, b, R, D, 1e-5, true), ref.subarray((R - 1) * D), 1e-4, 1e-4);
      return { ...all, passed: all.passed && last.passed, maxError: Math.max(all.maxError, last.maxError) };
    },
  },
  {
    name: 'layernorm (subgroup reduction)',
    group: 'ops',
    requires: ['subgroups'],
    async run({ runner }) {
      const [R, D] = [9, 256];
      const x = randn(R * D, 33, 2);
      const g = randn(D, 34);
      const b = randn(D, 35);
      runner.reduce = 'subgroup';
      try {
        return compare(await runner.layerNorm(x, g, b, R, D, 1e-5), ops.layerNorm(x, g, b, R, D, 1e-5), 1e-4, 1e-4);
      } finally {
        runner.reduce = 'workgroup';
      }
    },
  },
  ...(['add', 'mul', 'scale', 'biasAdd', 'gelu'] as const).map((op): SelfTestCase => ({
    name: `elementwise ${op} 300x700 (2-D grid)`,
    group: 'ops',
    async run({ runner }) {
      const [R, C] = [300, 700];
      const a = randn(R * C, 40, 4);
      const b = randn(op === 'biasAdd' ? C : R * C, 41);
      const ref =
        op === 'add' ? ops.add(a, b) : op === 'mul' ? ops.mul(a, b) : op === 'scale' ? ops.scale(a, 0.37) : op === 'biasAdd' ? ops.addBias(a.slice(), b, R, C) : ops.gelu(a);
      return compare(await runner.elementwise(op, a, R, C, op === 'scale' || op === 'gelu' ? undefined : b, 0.37), ref, 1e-5, 1e-5);
    },
  })),
  {
    name: 'gelu extreme inputs are finite',
    group: 'ops',
    async run({ runner }) {
      const a = Float32Array.from([-1e4, -100, -10, 0, 10, 100, 1e4, 3e38]);
      return compare(await runner.elementwise('gelu', a, 1, a.length), ops.gelu(a), 1e-3, 1e-6);
    },
  },
  {
    name: 'softmax rows (incl. large magnitudes)',
    group: 'ops',
    async run({ runner }) {
      const [R, C] = [7, 1000];
      const x = randn(R * C, 42, 30);
      x[5] = 1e4;
      return compare(await runner.softmax(x, R, C), ops.softmaxRows(x, R, C), 1e-6, 1e-4);
    },
  },
  {
    name: 'embedding lookup (f32 and int8 wte) with position offset',
    group: 'ops',
    async run({ runner }) {
      const [V, D, T] = [50, 40, 30];
      const wte = randn(V * D, 43);
      const wpe = randn(T * D, 44);
      const toks = [0, 49, 7, 7, 23];
      const pos0 = 11;
      const ref = new Float32Array(toks.length * D);
      toks.forEach((t, m) => {
        for (let d = 0; d < D; d++) ref[m * D + d] = wte[t * D + d] + wpe[(pos0 + m) * D + d];
      });
      const r1 = compare(await runner.embedding(toks, wte, wpe, V, D, pos0), ref, 1e-6);
      const { q, scales } = quantizeInt8(wte, V, D, 'row');
      const dq = dequantizeInt8(q, scales, V, D, 'row');
      const ref8 = new Float32Array(toks.length * D);
      toks.forEach((t, m) => {
        for (let d = 0; d < D; d++) ref8[m * D + d] = dq[t * D + d] + wpe[(pos0 + m) * D + d];
      });
      const r2 = compare(await runner.embedding(toks, wte, wpe, V, D, pos0, 'int8'), ref8, 1e-5);
      return { ...r1, passed: r1.passed && r2.passed, maxError: Math.max(r1.maxError, r2.maxError) };
    },
  },
  ...(['fused', 'unfused'] as const).flatMap((mode) =>
    [
      { rows: 1, pos0: 0 },
      { rows: 1, pos0: 37 },
      { rows: 9, pos0: 0 },
      { rows: 5, pos0: 12 },
      { rows: 64, pos0: 0 },
    ].map(({ rows, pos0 }): SelfTestCase => ({
      name: `attention ${mode} (causal, KV cache) H=4 hd=64 rows=${rows} pos0=${pos0}`,
      group: 'attention',
      async run({ runner }) {
        const [H, hd, ctxLen] = [4, 64, 128];
        const D = H * hd;
        const qkv = randn(rows * 3 * D, 50 + rows + pos0);
        const prevK = randn(H * pos0 * hd, 60 + pos0);
        const prevV = randn(H * pos0 * hd, 70 + pos0);
        const ref = new Float32Array(rows * D);
        for (let h = 0; h < H; h++) {
          const q = new Float32Array(rows * hd);
          const k = new Float32Array((pos0 + rows) * hd);
          const v = new Float32Array((pos0 + rows) * hd);
          k.set(prevK.subarray(h * pos0 * hd, (h + 1) * pos0 * hd));
          v.set(prevV.subarray(h * pos0 * hd, (h + 1) * pos0 * hd));
          for (let m = 0; m < rows; m++) {
            for (let d = 0; d < hd; d++) {
              q[m * hd + d] = qkv[m * 3 * D + h * hd + d];
              k[(pos0 + m) * hd + d] = qkv[m * 3 * D + D + h * hd + d];
              v[(pos0 + m) * hd + d] = qkv[m * 3 * D + 2 * D + h * hd + d];
            }
          }
          const o = ops.attentionHead(q, k, v, rows, hd, pos0);
          for (let m = 0; m < rows; m++) for (let d = 0; d < hd; d++) ref[m * D + h * hd + d] = o[m * hd + d];
        }
        return compare(await runner.attention(qkv, prevK, prevV, rows, pos0, H, hd, ctxLen, mode), ref, 1e-4, 1e-4);
      },
    })),
  ),
  {
    name: 'argmax (ties -> lowest index) over 50257 logits',
    group: 'sampling',
    async run({ runner }) {
      const x = randn(50257, 80);
      x[123] = 9;
      x[40000] = 9;
      const r = await runner.argmax(x);
      return { passed: r.index === 123 && r.value === 9, details: `got index ${r.index} value ${r.value}` };
    },
  },
  {
    name: 'top-k (k=40) with repetition penalty matches CPU',
    group: 'sampling',
    async run({ runner }) {
      const x = randn(8192, 81, 3);
      const pen = [5, 77, 8000, 1234];
      const xp = x.slice();
      for (const id of pen) xp[id] = xp[id] > 0 ? xp[id] / 1.3 : xp[id] * 1.3;
      const refIds = Array.from(ops.topK(xp, 40));
      const r = await runner.topk(x, 40, pen, 1.3);
      const idsOk = r.ids.every((id, i) => id === refIds[i]);
      const vals = compare(r.values, refIds.map((i) => xp[i]), 1e-6);
      return { ...vals, passed: idsOk && vals.passed, details: idsOk ? vals.details : `ids differ: gpu ${r.ids.slice(0, 8)} ref ${refIds.slice(0, 8)}` };
    },
  },
];

/** Micro model (odd dims, random weights) vs NumPy logits, all execution configurations. */
async function microFixture(baseUrl: string) {
  const model = await loadModelFromUrl(`${baseUrl}fixtures/micro-model/`);
  const exp = await (await fetch(`${baseUrl}fixtures/micro-model/expected.json`)).json();
  const raw = Uint8Array.from(atob(exp.fullLogits), (c) => c.charCodeAt(0));
  return { model, tokens: exp.tokens as number[], prefill: exp.prefillLength as number, full: new Float32Array(raw.buffer) };
}

/**
 * A copy of an f32 model whose large matrices hold exactly the values the GPU
 * sees in `format` (f16-rounded or int8-dequantized). Lets reduced-precision
 * GPU runs be checked tightly against the CPU engine.
 */
export function roundTripModel(model: LoadedModel, format: 'f16' | 'int8'): LoadedModel {
  const bytes = model.weightBytes.slice(0);
  const c = model.config;
  const mats: [string, 'row' | 'col'][] = [['wte', 'row']];
  for (let l = 0; l < c.nLayers; l++) for (const n of ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']) mats.push([`h.${l}.${n}`, 'col']);
  for (const [name, axis] of mats) {
    const t = model.tensorInfo(name);
    if (t.dtype !== 'f32') throw new Error('roundTripModel needs an f32 model');
    const [rows, cols] = t.shape;
    const w = model.tensorF32(name);
    let r: Float32Array;
    if (format === 'f16') r = Float32Array.from(f32ToHalfArray(w), halfToFloat);
    else {
      const { q, scales } = quantizeInt8(w, rows, cols, axis);
      r = dequantizeInt8(q, scales, rows, cols, axis);
    }
    new Float32Array(bytes, t.offset, rows * cols).set(r);
  }
  return new LoadedModel(model.manifest, bytes, model.tokenizerJson);
}

const modelConfigs: { name: string; opts: Partial<GpuEngineOptions> }[] = [
  { name: 'optimized f32 (matvec/tiled, fused)', opts: {} },
  { name: 'baseline f32 (naive, unfused)', opts: BASELINE_OPTIONS },
  { name: 'tiled-only f32', opts: { matmul: 'tiled' } },
  { name: 'subgroup layernorm', opts: { useSubgroups: true } },
];
const MODEL_TOL = 2e-4;

const modelCases: SelfTestCase[] = modelConfigs.flatMap(({ name, opts }): SelfTestCase[] => [
  {
    name: `micro model full-sequence logits vs NumPy — ${name}`,
    group: 'model',
    requires: opts.useSubgroups ? ['subgroups'] : undefined,
    async run({ runtime, baseUrl }) {
      const f = await microFixture(baseUrl);
      const e = await GpuEngine.create(runtime, f.model, opts);
      try {
        return compare(await e.forwardAllLogits(f.tokens), f.full, MODEL_TOL);
      } finally {
        e.dispose();
      }
    },
  },
  {
    name: `micro model KV-cache decode == full-sequence logits — ${name}`,
    group: 'kv-cache',
    requires: opts.useSubgroups ? ['subgroups'] : undefined,
    async run({ runtime, baseUrl }) {
      const f = await microFixture(baseUrl);
      const V = f.model.config.vocabSize;
      const e = await GpuEngine.create(runtime, f.model, opts);
      try {
        let maxError = 0;
        let passed = true;
        const first = await e.forward(f.tokens.slice(0, f.prefill), { kind: 'logits' });
        const rows = [{ got: first.logits!, i: f.prefill - 1 }];
        for (let i = f.prefill; i < f.tokens.length; i++) rows.push({ got: (await e.forward([f.tokens[i]], { kind: 'logits' })).logits!, i });
        for (const { got, i } of rows) {
          const c = compare(got, f.full.subarray(i * V, (i + 1) * V), MODEL_TOL);
          maxError = Math.max(maxError, c.maxError);
          passed &&= c.passed;
        }
        return { maxError, passed: passed && e.position === f.tokens.length, tolerance: `atol=${MODEL_TOL}` };
      } finally {
        e.dispose();
      }
    },
  },
]);

for (const format of ['f16', 'int8'] as const) {
  modelCases.push({
    name: `micro model ${format} weights: GPU vs CPU engine on identically ${format === 'f16' ? 'rounded' : 'quantized'} weights`,
    group: 'precision',
    async run({ runtime, baseUrl }) {
      const f = await microFixture(baseUrl);
      const V = f.model.config.vocabSize;
      const e = await GpuEngine.create(runtime, f.model, { weightFormat: format });
      const cpu = new CpuEngine(roundTripModel(f.model, format));
      try {
        const ref = cpu.forwardAllLogits(f.tokens);
        const gpu = await e.forwardAllLogits(f.tokens);
        const c = compare(gpu, ref, MODEL_TOL);
        const drift = compare(gpu, f.full, Infinity).maxError;
        const agree = Array.from({ length: f.tokens.length }, (_, i) => ops.argmax(gpu.subarray(i * V, (i + 1) * V)) === ops.argmax(f.full.subarray(i * V, (i + 1) * V))).filter(Boolean).length;
        return { ...c, details: `${c.details ?? ''} drift vs f32 NumPy logits: ${drift.toExponential(2)}; argmax agreement ${agree}/${f.tokens.length}` };
      } finally {
        e.dispose();
      }
    },
  });
}

modelCases.push(
  {
    name: 'micro model: GPU f32 decode vs CPU engine over a full context (32 steps)',
    group: 'kv-cache',
    async run({ runtime, baseUrl }) {
      const f = await microFixture(baseUrl);
      const g = await GpuEngine.create(runtime, f.model);
      const c = new CpuEngine(f.model);
      try {
        let maxError = 0;
        let tok = 1;
        for (let i = 0; i < f.model.config.contextLength; i++) {
          const a = await g.forward([tok], { kind: 'logits' });
          const b = await c.forward([tok], { kind: 'logits' });
          maxError = Math.max(maxError, compare(a.logits!, b.logits!, Infinity).maxError);
          tok = ops.argmax(b.logits!);
        }
        return { maxError, passed: maxError < MODEL_TOL, tolerance: `atol=${MODEL_TOL}` };
      } finally {
        g.dispose();
      }
    },
  },
  {
    name: 'tiny-shakespeare model last-token logits vs NumPy (f32)',
    group: 'model',
    async run({ runtime, baseUrl }) {
      const model: LoadedModel = await loadModelFromUrl(`${baseUrl}models/tiny-shakespeare/`);
      const exp = await (await fetch(`${baseUrl}fixtures/tiny_expected.json`)).json();
      const ref = new Float32Array(Uint8Array.from(atob(exp.lastLogits), (ch) => ch.charCodeAt(0)).buffer);
      const e = await GpuEngine.create(runtime, model);
      try {
        const r = await e.forward(exp.tokens, { kind: 'logits' });
        e.reset();
        const am = await e.forward(exp.tokens, { kind: 'argmax' });
        const c = compare(r.logits!, ref, MODEL_TOL);
        return { ...c, passed: c.passed && am.argmax === exp.argmax, details: `${c.details ?? ''} argmax gpu=${am.argmax} numpy=${exp.argmax}` };
      } finally {
        e.dispose();
      }
    },
  },
);

export const SELF_TESTS: SelfTestCase[] = [
  {
    name: 'compute smoke test (vector add)',
    group: 'runtime',
    async run({ runner }) {
      const a = Float32Array.from({ length: 1000 }, (_, i) => i);
      const b = Float32Array.from({ length: 1000 }, (_, i) => 2 * i);
      return compare(await runner.elementwise('add', a, 1, 1000, b), ops.add(a, b), 0);
    },
  },
  ...matmulCases,
  ...precisionCases,
  ...opCases,
  ...modelCases,
];

export async function runSelfTests(
  runtime: GpuRuntime,
  opts: { baseUrl?: string; filter?: (t: SelfTestCase) => boolean; onResult?: (r: SelfTestResult) => void } = {},
): Promise<SelfTestResult[]> {
  const runner = new KernelRunner(runtime);
  const baseUrl = opts.baseUrl ?? './';
  const results: SelfTestResult[] = [];
  try {
    for (const t of SELF_TESTS.filter(opts.filter ?? (() => true))) {
      const t0 = performance.now();
      let r: SelfTestResult;
      const missing = (t.requires ?? []).filter((f) => !runtime.device.features.has(f));
      if (missing.length) {
        r = { name: t.name, status: 'unsupported', details: `adapter/device lacks feature(s): ${missing.join(', ')}`, ms: 0 };
      } else {
        try {
          const out = await t.run({ runtime, runner, baseUrl });
          r = { name: t.name, status: out.passed ? 'pass' : 'fail', maxError: out.maxError, tolerance: out.tolerance, details: out.details, ms: performance.now() - t0 };
        } catch (e) {
          r = { name: t.name, status: 'fail', details: `exception: ${(e as Error).message}`, ms: performance.now() - t0 };
          runner.mm.releaseAll();
        }
      }
      results.push(r);
      opts.onResult?.(r);
    }
  } finally {
    runner.destroy();
  }
  return results;
}
