import { expect, test } from '@playwright/test';
import type { Iris } from '../../harness/main';

declare global {
  interface Window {
    iris: Iris;
  }
}

test('autotuner measures candidates, picks one, caches it and the tuned engine is correct', async ({ page }) => {
  await page.goto('/harness.html');
  await page.waitForSelector('body[data-ready="1"]');
  const r = await page.evaluate(async () => {
    const { iris } = window;
    localStorage.clear();
    const mgr = new iris.EngineManager();
    mgr.autotune = true;
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    await mgr.load(model, 'webgpu');
    const usableBeforeTuning = mgr.state.status === 'ready' && mgr.state.tuningStatus === 'running';
    await mgr.tuningDone;
    const first = mgr.state.tuning!;
    await mgr.reload('webgpu');
    const second = mgr.state.tuning!;
    const cpu = new iris.CpuEngine(model);
    const toks = [10, 200, 3000, 45, 7];
    const g = await mgr.state.engine!.forward(toks, { kind: 'logits' });
    const c = await cpu.forward(toks, { kind: 'logits' });
    let maxErr = 0;
    for (let i = 0; i < c.logits!.length; i++) maxErr = Math.max(maxErr, Math.abs(g.logits![i] - c.logits![i]));
    return { usableBeforeTuning, status: mgr.state.tuningStatus, first, second: { fromCache: second.fromCache, matvecBT: second.matvecBT }, maxErr, desc: mgr.state.engine!.description };
  });
  console.log('autotune measurements:\n' + r.first.measurements.map((m) => `${m.kind} ${m.config} ${m.ms.toFixed(3)} ms`).join('\n'));
  console.log('chosen:', JSON.stringify({ matvec: r.first.matvec, matvecBT: r.first.matvecBT, tiled: r.first.tiled, timing: r.first.timing }));
  expect(r.usableBeforeTuning).toBe(true); // engine usable immediately; tuning runs in the background
  expect(r.first.fromCache).toBe(false);
  expect(r.first.measurements.length).toBeGreaterThan(10);
  expect(r.second.fromCache).toBe(true);
  expect(r.second.matvecBT).toEqual(r.first.matvecBT);
  expect(r.maxErr).toBeLessThan(2e-4);
});
