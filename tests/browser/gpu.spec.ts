/**
 * GPU correctness: runs the self-test suite (every kernel + full model, GPU vs
 * CPU/NumPy references) inside Chromium with real WebGPU execution.
 * Tests that need an optional feature the adapter lacks are reported as
 * skipped with the reason (hardware limitation), never as passed.
 */
import { expect, test } from '@playwright/test';
import type { Iris } from '../../harness/main';

declare global {
  interface Window {
    iris: Iris;
  }
}

test.describe.configure({ mode: 'serial' });

test('WebGPU initialises and reports real adapter capabilities', async ({ page }) => {
  await page.goto('/harness.html');
  await page.waitForSelector('body[data-ready="1"]');
  const report = await page.evaluate(async () => {
    const rt = await window.iris.GpuRuntime.create();
    return rt.report;
  });
  console.log('[adapter]', JSON.stringify(report.adapter), 'features:', report.enabledFeatures.join(','));
  expect(report.available).toBe(true);
  expect(report.limits.maxStorageBufferBindingSize).toBeGreaterThan(0);
});

test('GPU self-test: kernels and model vs CPU/NumPy references', async ({ page }) => {
  await page.goto('/harness.html');
  await page.waitForSelector('body[data-ready="1"]');
  const names: string[] = await page.evaluate(() => window.iris.SELF_TESTS.map((t) => t.name));
  expect(names.length).toBeGreaterThan(40);
  const results = await page.evaluate(async () => {
    const rt = await window.iris.GpuRuntime.create();
    return window.iris.runSelfTests(rt, { baseUrl: '/' });
  });
  const lines = results.map((r) => `${r.status.toUpperCase().padEnd(11)} ${r.name}  maxErr=${r.maxError?.toExponential(2) ?? '-'} ${r.tolerance ?? ''} ${r.details ?? ''} (${r.ms.toFixed(0)} ms)`);
  console.log(lines.join('\n'));
  const failures = results.filter((r) => r.status === 'fail');
  expect(failures, lines.filter((l) => l.startsWith('FAIL')).join('\n')).toHaveLength(0);
  expect(results.filter((r) => r.status === 'pass').length).toBeGreaterThan(40);
});
