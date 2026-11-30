import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import * as ops from '../../src/cpu/reference/ops';
import { FIXTURES, flat, maxAbsDiff } from './helpers';

const F = JSON.parse(readFileSync(join(FIXTURES, 'ops.json'), 'utf8'));
const TOL = 1e-5; // float32 storage of float64 NumPy results

describe('CPU reference ops vs NumPy', () => {
  it('matmul', () => {
    const out = ops.matmul(flat(F.matmul.a), flat(F.matmul.b), 5, 7, 3);
    expect(maxAbsDiff(out, flat(F.matmul.out))).toBeLessThan(TOL);
  });
  it('matmul with transposed B', () => {
    const b = flat(F.matmul.b);
    const bt = new Float32Array(21);
    for (let k = 0; k < 7; k++) for (let n = 0; n < 3; n++) bt[n * 7 + k] = b[k * 3 + n];
    expect(maxAbsDiff(ops.matmul(flat(F.matmul.a), bt, 5, 7, 3, true), flat(F.matmul.out))).toBeLessThan(TOL);
  });
  it('layer norm', () => {
    const L = F.layerNorm;
    const out = ops.layerNorm(flat(L.x), Float32Array.from(L.gamma), Float32Array.from(L.beta), 3, 10, L.eps);
    expect(maxAbsDiff(out, flat(L.out))).toBeLessThan(TOL);
  });
  it('gelu', () => expect(maxAbsDiff(ops.gelu(flat(F.gelu.x)), flat(F.gelu.out))).toBeLessThan(TOL));
  it('softmax', () => expect(maxAbsDiff(ops.softmaxRows(flat(F.softmax.x), 3, 10), flat(F.softmax.out))).toBeLessThan(TOL));
  it('causal attention with KV offset', () => {
    const A = F.attention;
    const q = flat(A.q);
    const k = flat(A.k);
    const v = flat(A.v);
    const expected = flat(A.out);
    for (let h = 0; h < 2; h++) {
      const out = ops.attentionHead(q.subarray(h * 12, h * 12 + 12), k.subarray(h * 20, h * 20 + 20), v.subarray(h * 20, h * 20 + 20), 3, 4, A.pos0);
      expect(maxAbsDiff(out, expected.subarray(h * 12, h * 12 + 12))).toBeLessThan(TOL);
    }
  });
  it('elementwise ops, argmax, topK', () => {
    const a = Float32Array.from([1, -2, 3]);
    const b = Float32Array.from([4, 5, -6]);
    expect(Array.from(ops.add(a, b))).toEqual([5, 3, -3]);
    expect(Array.from(ops.mul(a, b))).toEqual([4, -10, -18]);
    expect(Array.from(ops.scale(a, 2))).toEqual([2, -4, 6]);
    expect(Array.from(ops.addBias(Float32Array.from([1, 1, 1, 1]), Float32Array.from([1, 2]), 2, 2))).toEqual([2, 3, 2, 3]);
    expect(ops.argmax(Float32Array.from([1, 5, 5, 2]))).toBe(1);
    expect(Array.from(ops.topK(Float32Array.from([1, 5, 5, 2, 9]), 3))).toEqual([4, 1, 2]);
  });
});
