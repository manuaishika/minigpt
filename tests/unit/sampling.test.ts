import { describe, expect, it } from 'vitest';
import { createRng, sampleFromCandidates, sampleFromLogits } from '../../src/core/generation/sampling';

const base = { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 };
const logits = Float32Array.from([1, 3, 2, 0.5]);

describe('sampling', () => {
  it('rng is deterministic', () => {
    const a = createRng(5);
    const b = createRng(5);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });
  it('greedy picks argmax with lowest-id tie break', () => {
    expect(sampleFromLogits(logits, { ...base, temperature: 0 }, createRng(1))).toBe(1);
    expect(sampleFromLogits(Float32Array.from([2, 2]), { ...base, temperature: 0 }, createRng(1))).toBe(0);
  });
  it('top-k=1 equals greedy', () => {
    for (let s = 0; s < 20; s++) expect(sampleFromLogits(logits, { ...base, topK: 1 }, createRng(s))).toBe(1);
  });
  it('top-k restricts support', () => {
    const rng = createRng(3);
    for (let i = 0; i < 500; i++) expect([1, 2]).toContain(sampleFromLogits(logits, { ...base, topK: 2 }, rng));
  });
  it('top-p restricts support to the nucleus', () => {
    const rng = createRng(4);
    // probs ~ [0.09, 0.64, 0.24, 0.05]: top-p 0.7 keeps {1, 2}
    for (let i = 0; i < 500; i++) expect([1, 2]).toContain(sampleFromLogits(logits, { ...base, topP: 0.7 }, rng));
  });
  it('empirical distribution matches softmax at temperature 1', () => {
    const rng = createRng(9);
    const counts = [0, 0, 0, 0];
    const N = 20000;
    for (let i = 0; i < N; i++) counts[sampleFromLogits(logits, base, rng)]++;
    const e = Array.from(logits, Math.exp);
    const z = e.reduce((a, b) => a + b);
    counts.forEach((c, i) => expect(Math.abs(c / N - e[i] / z)).toBeLessThan(0.015));
  });
  it('repetition penalty demotes seen tokens', () => {
    expect(sampleFromLogits(logits, { ...base, temperature: 0, repetitionPenalty: 2 }, createRng(1), new Set([1]))).toBe(2);
    expect(sampleFromCandidates({ ids: [7, 9], logits: [-1, -1.5] }, { ...base, temperature: 0, repetitionPenalty: 2 }, createRng(1), new Set([7]))).toBe(9);
  });
});
