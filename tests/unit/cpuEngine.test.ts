import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CpuEngine } from '../../src/cpu/reference/cpuEngine';
import { ContextOverflowError } from '../../src/core/engine';
import { FIXTURES, b64ToF32, loadModelDir, maxAbsDiff } from './helpers';

const dir = join(FIXTURES, 'micro-model');
const expected = JSON.parse(readFileSync(join(dir, 'expected.json'), 'utf8'));
const full = b64ToF32(expected.fullLogits);
const tokens: number[] = expected.tokens;
const model = loadModelDir(dir);
const V = model.config.vocabSize;
const FP32_TOL = 2e-4;

describe('CPU engine vs NumPy reference (micro model, odd dims)', () => {
  it('full-sequence logits match', () => {
    const e = new CpuEngine(model);
    expect(maxAbsDiff(e.forwardAllLogits(tokens), full)).toBeLessThan(FP32_TOL);
  });

  it('KV-cached incremental decoding matches full-sequence logits', async () => {
    const e = new CpuEngine(model);
    const P = expected.prefillLength;
    const first = await e.forward(tokens.slice(0, P), { kind: 'logits' });
    expect(maxAbsDiff(first.logits!, full.subarray((P - 1) * V, P * V))).toBeLessThan(FP32_TOL);
    for (let i = P; i < tokens.length; i++) {
      const r = await e.forward([tokens[i]], { kind: 'logits' });
      expect(maxAbsDiff(r.logits!, full.subarray(i * V, (i + 1) * V))).toBeLessThan(FP32_TOL);
    }
    expect(e.position).toBe(tokens.length);
  });

  it('sequence length 1 and maximum context', async () => {
    const e = new CpuEngine(model);
    const r = await e.forward([tokens[0]], { kind: 'logits' });
    expect(maxAbsDiff(r.logits!, full.subarray(0, V))).toBeLessThan(FP32_TOL);
    e.reset();
    const maxSeq = Array.from({ length: model.config.contextLength }, (_, i) => (i * 7) % V);
    await e.forward(maxSeq, { kind: 'argmax' });
    await expect(e.forward([1], { kind: 'argmax' })).rejects.toBeInstanceOf(ContextOverflowError);
  });

  it('rejects empty input and out-of-range ids', async () => {
    const e = new CpuEngine(model);
    await expect(e.forward([], { kind: 'logits' })).rejects.toThrow(/no tokens/);
    await expect(e.forward([V], { kind: 'logits' })).rejects.toThrow(/out of range/);
  });

  it('argmax / topk readback with repetition penalty', async () => {
    const e = new CpuEngine(model);
    const lg = (await e.forward(tokens.slice(0, 4), { kind: 'logits' })).logits!;
    e.reset();
    const am = (await e.forward(tokens.slice(0, 4), { kind: 'argmax' })).argmax!;
    expect(lg[am]).toBe(Math.max(...lg));
    e.reset();
    const tk = (await e.forward(tokens.slice(0, 4), { kind: 'topk', k: 5, penaltyTokens: [am], penalty: 1e6 })).topk!;
    expect(tk.ids.length).toBe(5);
    expect(Array.from(tk.ids)).not.toContain(lg[am] > 0 ? am : -1);
    for (let i = 1; i < 5; i++) expect(tk.logits[i - 1]).toBeGreaterThanOrEqual(tk.logits[i]);
  });
});
