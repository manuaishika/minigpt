/**
 * Engine-level browser tests: generation on the GPU, cancellation, device-loss
 * recovery, CPU fallback, memory budget enforcement and invalid model handling.
 */
import { expect, test } from '@playwright/test';
import type { Iris } from '../../harness/main';

declare global {
  interface Window {
    iris: Iris;
  }
}

test.beforeEach(async ({ page }) => {
  await page.goto('/harness.html');
  await page.waitForSelector('body[data-ready="1"]');
});

test('tiny model generates text on the GPU (greedy == CPU greedy)', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const tok = new iris.ByteBPETokenizer(model.tokenizerJson as never);
    const rt = await iris.GpuRuntime.create();
    const gpu = await iris.GpuEngine.create(rt, model);
    const cpu = new iris.CpuEngine(model);
    const sampling = { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 };
    const g = await iris.generate(gpu, tok, 'ROMEO:\n', { maxNewTokens: 40, sampling });
    const c = await iris.generate(cpu, tok, 'ROMEO:\n', { maxNewTokens: 40, sampling });
    const s = await iris.generate(gpu, tok, 'KING:\n', { maxNewTokens: 30, sampling: { temperature: 0.8, topK: 40, topP: 0.95, repetitionPenalty: 1.1, seed: 7 } });
    const s2 = await iris.generate(gpu, tok, 'KING:\n', { maxNewTokens: 30, sampling: { temperature: 0.8, topK: 40, topP: 0.95, repetitionPenalty: 1.1, seed: 7 } });
    return { g: g.text, c: c.text, gStats: g.stats, sample: s.text, sample2: s2.text, sMode: s.stats.readbackMode, backend: gpu.backend };
  });
  console.log('GPU greedy:', JSON.stringify(r.g));
  console.log('GPU sampled:', JSON.stringify(r.sample));
  console.log('stats:', JSON.stringify(r.gStats));
  expect(r.backend).toBe('webgpu');
  expect(r.g.length).toBeGreaterThan(20);
  expect(r.g).toBe(r.c); // same greedy continuation on GPU and CPU
  expect(r.gStats.readbackMode).toBe('argmax');
  expect(r.sMode).toBe('topk');
  expect(r.sample).toBe(r.sample2); // seeded sampling is reproducible
});

test('KV-cache prefix reuse gives identical results to a cold start', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const tok = new iris.ByteBPETokenizer(model.tokenizerJson as never);
    const rt = await iris.GpuRuntime.create();
    const e = await iris.GpuEngine.create(rt, model);
    const greedy = { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 };
    const cache = { tokens: [] as number[] };
    const p1 = tok.encode('First Citizen:\nBefore we proceed');
    await iris.generate(e, tok, p1, { maxNewTokens: 1, sampling: greedy, cache });
    const p2 = [...p1, ...tok.encode(' any further, hear me speak.')];
    const warm = await iris.generate(e, tok, p2, { maxNewTokens: 20, sampling: greedy, cache });
    const cold = await iris.generate(e, tok, p2, { maxNewTokens: 20, sampling: greedy });
    return { warmText: warm.text, coldText: cold.text, reused: warm.stats.reusedTokens, prefill: warm.stats.prefillTokens, p1: p1.length };
  });
  expect(r.reused).toBe(r.p1);
  expect(r.prefill).toBeGreaterThan(0);
  expect(r.warmText).toBe(r.coldText);
});

test('generation can be cancelled', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const tok = new iris.ByteBPETokenizer(model.tokenizerJson as never);
    const rt = await iris.GpuRuntime.create();
    const e = await iris.GpuEngine.create(rt, model);
    const ac = new AbortController();
    const res = await iris.generate(e, tok, 'To be', {
      maxNewTokens: 200, sampling: { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 }, signal: ac.signal, stopTokens: [],
      onToken: ({ index }) => { if (index === 4) ac.abort(); },
    });
    return res.stats;
  });
  expect(r.stopReason).toBe('cancelled');
  expect(r.generatedTokens).toBe(5);
});

test('generation stops at the context limit (prompt truncated to fit)', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const tok = new iris.ByteBPETokenizer(model.tokenizerJson as never);
    const rt = await iris.GpuRuntime.create();
    const e = await iris.GpuEngine.create(rt, model);
    const prompt = Array.from({ length: 200 }, (_, i) => (i * 37) % 8000);
    const res = await iris.generate(e, tok, prompt, { maxNewTokens: 1000, sampling: { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 }, stopTokens: [] });
    return { ...res.stats, position: e.position };
  });
  expect(r.truncatedPrompt).toBe(true);
  expect(r.stopReason).toBe('context');
  expect(r.position).toBe(256);
  expect(r.promptTokens + r.generatedTokens).toBe(257); // last sampled token is never fed back
});

test('device loss is detected and the manager recovers onto a new GPU device', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const mgr = new iris.EngineManager();
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    await mgr.load(model, 'webgpu');
    const before = mgr.state.backend;
    const firstRuntime = mgr.runtime!;
    const tok = mgr.state.tokenizer!;
    const oldEngine = mgr.state.engine!;
    firstRuntime.device.destroy(); // simulate device loss
    let errorOnOld = '';
    try {
      await oldEngine.forward([1, 2, 3], { kind: 'argmax' });
    } catch (e) {
      errorOnOld = (e as Error).constructor.name + ': ' + (e as Error).message;
    }
    for (let i = 0; i < 100 && (mgr.state.status !== 'ready' || mgr.state.engine === oldEngine); i++) await new Promise((r) => setTimeout(r, 50));
    const res = await iris.generate(mgr.state.engine!, tok, 'ROMEO:', { maxNewTokens: 5, sampling: { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, seed: 1 } });
    return { before, after: mgr.state.backend, lost: mgr.state.deviceLostCount, newRuntime: mgr.runtime !== firstRuntime, errorOnOld, text: res.text, log: mgr.state.log };
  });
  console.log(r.log.join('\n'));
  expect(r.before).toBe('webgpu');
  expect(r.errorOnOld).toMatch(/DeviceLost|lost|destroyed/i);
  expect(r.lost).toBe(1);
  expect(r.after).toBe('webgpu');
  expect(r.newRuntime).toBe(true);
  expect(r.text.length).toBeGreaterThan(0);
});

test('memory budget is enforced before allocation', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const rt = await iris.GpuRuntime.create();
    try {
      await iris.GpuEngine.create(rt, model, { budgetBytes: 4 * 1024 * 1024 });
      return 'created';
    } catch (e) {
      return `${(e as Error).constructor.name}: ${(e as Error).message}`;
    }
  });
  expect(r).toMatch(/BudgetExceededError.*budget is 4\.0 MiB/);
});

test('invalid model metadata is rejected (no random weights substituted)', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    try {
      await iris.loadModelFromUrl('/models/does-not-exist/');
      return 'loaded';
    } catch (e) {
      return (e as Error).message;
    }
  });
  expect(r).toMatch(/failed to fetch|HTTP 404|not an iris-gpt|Unexpected token/);
});

test('missing optional features: engine works with subgroups and timestamps disabled', async ({ page }) => {
  const r = await page.evaluate(async () => {
    const { iris } = window;
    const rt = await iris.GpuRuntime.create({ disableFeatures: ['subgroups', 'timestamp-query', 'shader-f16'] });
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const e = await iris.GpuEngine.create(rt, model);
    const out = await e.forward([1, 2, 3, 4], { kind: 'argmax' });
    let err = '';
    try {
      await iris.GpuEngine.create(rt, model, { useSubgroups: true });
    } catch (x) {
      err = (x as Error).message;
    }
    return { features: rt.report.enabledFeatures, gpuMs: out.timings.gpuMs, argmax: out.argmax, err };
  });
  expect(r.features).not.toContain('subgroups');
  expect(r.gpuMs).toBeUndefined(); // no timestamp queries -> no GPU time is claimed
  expect(r.argmax).toBeGreaterThanOrEqual(0);
  expect(r.err).toMatch(/subgroups/);
});
