import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { LoadedModel, parseManifest } from '../../src/core/model/modelFormat';

export const FIXTURES = join(__dirname, '..', '..', 'public', 'fixtures');
export const SHIPPED = join(__dirname, '..', '..', 'public', 'models', 'tiny-shakespeare');

export function loadModelDir(dir: string): LoadedModel {
  const manifest = parseManifest(JSON.parse(readFileSync(join(dir, 'model.json'), 'utf8')));
  const buf = readFileSync(join(dir, manifest.weights.file));
  const weights = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const tok = manifest.tokenizer ? JSON.parse(readFileSync(join(dir, manifest.tokenizer.file), 'utf8')) : null;
  return new LoadedModel(manifest, weights, tok);
}

export function b64ToF32(s: string): Float32Array {
  const b = Buffer.from(s, 'base64');
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

export const flat = (a: number[][] | number[][][]): Float32Array => Float32Array.from((a as unknown[]).flat(2) as number[]);

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error(`length mismatch ${a.length} vs ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}
