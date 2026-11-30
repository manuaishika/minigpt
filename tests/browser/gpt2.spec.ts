/**
 * GPT-2 small (124M) on the WebGPU engine. Runs only if the model has been
 * imported locally with `npm run import:gpt2` (it is not stored in git).
 */
import { existsSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import type { Iris } from '../../harness/main';

declare global {
  interface Window {
    iris: Iris;
  }
}

const installed = existsSync('public/models/gpt2/model.json') && existsSync('public/models/gpt2/expected.json');

test('GPT-2 small: GPU logits match NumPy reference and greedy text is sensible', async ({ page }) => {
  test.skip(!installed, 'GPT-2 not imported (run `npm run import:gpt2`)');
  await page.goto('/harness.html');
  await page.waitForSelector('body[data-ready="1"]');
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const exp = await (await fetch('/models/gpt2/expected.json')).json();
    const ref = new Float32Array(Uint8Array.from(atob(exp.lastLogits), (c) => c.charCodeAt(0)).buffer);
    const model = await iris.loadModelFromUrl('/models/gpt2/');
    const tok = new iris.ByteBPETokenizer(model.tokenizerJson as never);
    const ids = tok.encode(exp.prompt);
    const rt = await iris.GpuRuntime.create();
    const e = await iris.GpuEngine.create(rt, model, { weightFormat: 'f16' });
    const out = await e.forward(ids, { kind: 'logits' });
    let maxErr = 0;
    let maxRef = 0;
    for (let i = 0; i < ref.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(out.logits![i] - ref[i]));
      maxRef = Math.max(maxRef, Math.abs(ref[i]));
    }
    e.reset();
    const gen = await iris.generate(e, tok, 'The meaning of life is', { maxNewTokens: 16, sampling: { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 } });
    return { idsMatch: JSON.stringify(ids) === JSON.stringify(exp.tokens), maxErr, maxRef, argmax: out.logits!.indexOf(Math.max(...out.logits!)), expArgmax: exp.argmax, text: gen.text, stats: gen.stats, mem: e.memory() };
  });
  console.log('GPT-2 greedy:', JSON.stringify(r.text), '\nstats:', JSON.stringify(r.stats), '\nmemory MiB:', (r.mem.totalBytes / 2 ** 20).toFixed(1), 'max |err|:', r.maxErr, 'max |logit|:', r.maxRef);
  expect(r.idsMatch).toBe(true);
  expect(r.argmax).toBe(r.expArgmax);
  expect(r.maxErr).toBeLessThan(1e-2);
  expect(r.text.length).toBeGreaterThan(10);
});
