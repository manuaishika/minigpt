import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CpuEngine } from '../../src/cpu/reference/cpuEngine';
import { analyze, attentionMatrix, logitLens } from '../../src/cpu/reference/interp';
import { candidateDistribution } from '../../src/core/generation/generator';
import { FIXTURES, loadModelDir, maxAbsDiff } from './helpers';

const model = loadModelDir(join(FIXTURES, 'micro-model'));
const toks = [3, 96, 0, 41, 41, 7, 88, 12];

describe('interpretability probes', () => {
  const a = analyze(model, toks);
  it('captures one causal, normalised attention matrix per layer and head', () => {
    expect(a.attn.length).toBe(model.config.nLayers);
    expect(a.attn[0].length).toBe(model.config.nHeads);
    const T = toks.length;
    for (const layer of a.attn) {
      for (const m of layer) {
        for (let i = 0; i < T; i++) {
          let s = 0;
          for (let j = 0; j < T; j++) {
            if (j > i) expect(m[i * T + j]).toBe(0);
            s += m[i * T + j];
          }
          expect(Math.abs(s - 1)).toBeLessThan(1e-5);
        }
      }
    }
    const mean = attentionMatrix(a, 1, 'mean');
    expect(Math.abs(mean[2 * T] + mean[2 * T + 1] + mean[2 * T + 2] - 1)).toBeLessThan(1e-5);
  });
  it('capturing does not change the model output', () => {
    const plain = new CpuEngine(model).forwardAllLogits(toks);
    const e = new CpuEngine(model);
    e.forwardHidden(toks, { attn: [], resid: [] });
    e.reset();
    expect(maxAbsDiff(e.forwardAllLogits(toks), plain)).toBe(0);
  });
  it('logit lens at the final layer equals the model prediction', () => {
    const V = model.config.vocabSize;
    const logits = new CpuEngine(model).forwardAllLogits(toks);
    const pos = 4;
    const lens = logitLens(a, pos, 3);
    expect(lens.length).toBe(model.config.nLayers + 1);
    const row = logits.subarray(pos * V, (pos + 1) * V);
    const argmax = row.indexOf(Math.max(...row));
    expect(lens.at(-1)!.top[0].id).toBe(argmax);
    expect(lens.at(-1)!.targetRank).toBeGreaterThanOrEqual(1);
    const ps = lens.at(-1)!.top.map((t) => t.prob);
    expect(ps[0]).toBeGreaterThanOrEqual(ps[1]);
  });
  it('candidate distribution is a normalised softmax with entropy', () => {
    const d = candidateDistribution([2, 1, 0], 1);
    expect(Math.abs(d.probs.reduce((x, y) => x + y) - 1)).toBeLessThan(1e-12);
    expect(d.probs[0]).toBeGreaterThan(d.probs[1]);
    expect(d.entropy).toBeGreaterThan(0);
    expect(candidateDistribution([0, 0], 1).entropy).toBeCloseTo(Math.LN2, 10);
  });
});
