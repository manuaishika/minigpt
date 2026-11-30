/**
 * Minimal WGSL composition: compile-time constants, includes and weight-format
 * loaders. Kept deliberately small and explicit (no generic preprocessor).
 *
 *   //#include weights   -> binding(10) W (+ binding(11) WS for int8) and fn load_w(idx, out_col) -> f32
 *   //#include epilogue  -> shaders/common/epilogue.wgsl
 *   //#include reduce    -> shaders/common/reduce_{workgroup|subgroup}.wgsl
 *
 * Defines become `const NAME: u32 = ...;` / `const NAME: bool = ...;` declarations,
 * so tile sizes, workgroup sizes and fusion flags are constant-folded.
 */
const SOURCES = import.meta.glob('/shaders/**/*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

export type WeightFormat = 'f32' | 'f16' | 'f16native' | 'int8';
export type ReduceMode = 'workgroup' | 'subgroup';
export type Defines = Record<string, number | boolean>;

export function shaderSource(path: string): string {
  const src = SOURCES[`/shaders/${path}`];
  if (src === undefined) throw new Error(`shader not found: ${path}`);
  return src;
}

/** Weight loader snippets. All formats expose load_w(element_index, output_feature) -> f32. */
export const WEIGHT_LOADERS: Record<WeightFormat, string> = {
  f32: `@group(0) @binding(10) var<storage, read> W: array<f32>;
fn load_w(i: u32, n: u32) -> f32 { return W[i]; }`,
  // IEEE half pairs packed little-endian in u32 words; unpack2x16float is core WGSL,
  // so this path needs no optional feature.
  f16: `@group(0) @binding(10) var<storage, read> W: array<u32>;
fn load_w(i: u32, n: u32) -> f32 {
  let p = unpack2x16float(W[i >> 1u]);
  return select(p.x, p.y, (i & 1u) == 1u);
}`,
  // Same bytes as 'f16', read through native f16 loads (requires 'shader-f16').
  f16native: `@group(0) @binding(10) var<storage, read> W: array<f16>;
fn load_w(i: u32, n: u32) -> f32 { return f32(W[i]); }`,
  // Symmetric per-output-feature int8: w = q * WS[n], q in [-127, 127], 4 per u32.
  int8: `@group(0) @binding(10) var<storage, read> W: array<u32>;
@group(0) @binding(11) var<storage, read> WS: array<f32>;
fn load_w(i: u32, n: u32) -> f32 {
  let word = W[i >> 2u];
  let q = bitcast<i32>(word << (24u - 8u * (i & 3u))) >> 24u;
  return f32(q) * WS[n];
}`,
};

export interface ComposeOptions {
  defines?: Defines;
  weights?: WeightFormat;
  reduce?: ReduceMode;
}

export function composeShader(path: string, opts: ComposeOptions = {}): string {
  let body = shaderSource(path);
  const enables: string[] = [];
  if (opts.weights === 'f16native') enables.push('enable f16;');
  if (opts.reduce === 'subgroup') enables.push('enable subgroups;');
  const consts = Object.entries(opts.defines ?? {}).map(([k, v]) => {
    if (typeof v === 'boolean') return `const ${k}: bool = ${v};`;
    if (!Number.isInteger(v) || v < 0) throw new Error(`define ${k} must be a non-negative integer or boolean`);
    return `const ${k}: u32 = ${v}u;`;
  });
  if (body.includes('//#include weights')) {
    if (!opts.weights) throw new Error(`${path} needs a weight format`);
    body = body.replace('//#include weights', WEIGHT_LOADERS[opts.weights]);
  }
  body = body.replace('//#include epilogue', shaderSource('common/epilogue.wgsl'));
  if (body.includes('//#include reduce')) {
    const mode = opts.reduce ?? 'workgroup';
    body = body.replace('//#include reduce', shaderSource(`common/reduce_${mode}.wgsl`));
    const sg = mode === 'subgroup';
    body = body.replaceAll('/*#REDUCE_ARGS*/', sg ? ', @builtin(subgroup_invocation_id) sg_lane: u32' : '');
    body = body.replaceAll('/*#REDUCE_PASS*/', sg ? ', sg_lane' : '');
  }
  return [...enables, ...consts, shaderSource('common/prelude.wgsl'), body].join('\n');
}

export function shaderKey(path: string, opts: ComposeOptions): string {
  const d = Object.entries(opts.defines ?? {}).sort(([a], [b]) => a.localeCompare(b));
  return `${path}|${opts.weights ?? '-'}|${opts.reduce ?? '-'}|${d.map(([k, v]) => `${k}=${v}`).join(',')}`;
}
