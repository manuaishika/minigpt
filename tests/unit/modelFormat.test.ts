import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { PRESETS, parameterCount, validateConfig } from '../../src/core/config/modelConfig';
import { LoadedModel, ModelFormatError, floatToHalf, halfToFloat, parseManifest } from '../../src/core/model/modelFormat';
import { FIXTURES } from './helpers';

const raw = JSON.parse(readFileSync(join(FIXTURES, 'micro-model', 'model.json'), 'utf8'));
const clone = () => JSON.parse(JSON.stringify(raw));

describe('model config', () => {
  it('parameter counts match Python', () => {
    expect(parameterCount(PRESETS.tiny)).toBe(5_322_240);
    expect(parameterCount(PRESETS.gpt2)).toBe(124_439_808);
    expect(parameterCount(PRESETS.small)).toBeGreaterThanOrEqual(10_000_000);
    expect(parameterCount(PRESETS.small)).toBeLessThanOrEqual(15_000_000);
  });
  it('rejects invalid configs', () => {
    expect(() => validateConfig({ ...PRESETS.tiny, nHeads: 3 })).toThrow(/divisible/);
    expect(() => validateConfig({ ...PRESETS.tiny, dModel: 0 })).toThrow(/dModel/);
    expect(() => validateConfig(null)).toThrow();
  });
});

describe('model manifest validation', () => {
  it('accepts the fixture', () => {
    const m = parseManifest(raw);
    expect(m.parameterCount).toBe(parameterCount(m.config));
  });
  it('rejects wrong format/version', () => {
    expect(() => parseManifest({ ...clone(), format: 'other' })).toThrow(ModelFormatError);
    expect(() => parseManifest({ ...clone(), formatVersion: 2 })).toThrow(/formatVersion/);
  });
  it('detects missing, unexpected and mis-shaped tensors', () => {
    const a = clone();
    a.tensors = a.tensors.filter((t: { name: string }) => t.name !== 'wpe');
    expect(() => parseManifest(a)).toThrow(/missing tensor wpe/);
    const b = clone();
    b.tensors.push({ ...b.tensors[0], name: 'bogus' });
    expect(() => parseManifest(b)).toThrow(/unexpected tensor bogus/);
    const c = clone();
    c.tensors[0].shape = [96, 48];
    expect(() => parseManifest(c)).toThrow(/shape/);
    const d = clone();
    d.tensors[0].offset = d.weights.byteLength;
    expect(() => parseManifest(d)).toThrow(/outside/);
  });
  it('rejects truncated weight buffers', () => {
    expect(() => new LoadedModel(parseManifest(raw), new ArrayBuffer(16), null)).toThrow(/bytes/);
  });
});

describe('float16 conversion', () => {
  it('round-trips representative values exactly', () => {
    for (const v of [0, -0, 1, -2.5, 65504, 6.103515625e-5, 5.960464477539063e-8, 0.333251953125]) {
      expect(halfToFloat(floatToHalf(v))).toBe(v);
    }
    expect(halfToFloat(floatToHalf(1e6))).toBe(Infinity);
    expect(Number.isNaN(halfToFloat(floatToHalf(NaN)))).toBe(true);
  });
  it('rounds to nearest even within half-ulp', () => {
    for (let i = 0; i < 2000; i++) {
      const v = (Math.sin(i) * 1000) / (1 + (i % 17));
      const h = halfToFloat(floatToHalf(v));
      expect(Math.abs(h - v)).toBeLessThanOrEqual(Math.abs(v) * 2 ** -11 + 1e-7);
    }
  });
});
