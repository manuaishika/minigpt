import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CpuEngine } from '../../src/cpu/reference/cpuEngine';
import { FIXTURES, SHIPPED, b64ToF32, loadModelDir, maxAbsDiff } from './helpers';

describe('shipped tiny-shakespeare model', () => {
  const model = loadModelDir(SHIPPED);
  const exp = JSON.parse(readFileSync(join(FIXTURES, 'tiny_expected.json'), 'utf8'));
  it('manifest is consistent', () => {
    expect(model.manifest.parameterCount).toBe(5_322_240);
    expect(model.config).toMatchObject({ vocabSize: 8192, dModel: 256, nLayers: 4, nHeads: 4, contextLength: 256, dFF: 1024 });
  });
  it('CPU engine logits match the NumPy reference', async () => {
    const e = new CpuEngine(model);
    const r = await e.forward(exp.tokens, { kind: 'logits' });
    expect(maxAbsDiff(r.logits!, b64ToF32(exp.lastLogits))).toBeLessThan(5e-4);
    e.reset();
    expect((await e.forward(exp.tokens, { kind: 'argmax' })).argmax).toBe(exp.argmax);
  });
});
