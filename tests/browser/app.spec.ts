/**
 * UI tests for the application shell: GPU backend reporting, generation,
 * cancellation, CPU fallback visibility, hardware report and model manager.
 */
import { expect, test } from '@playwright/test';

test('app loads the model on WebGPU and generates text', async ({ page }) => {
  await page.goto('/');
  const badge = page.getByTestId('backend-badge');
  await expect(badge).toHaveAttribute('data-backend', 'webgpu', { timeout: 60_000 });
  await expect(badge).toContainText('WEBGPU');
  await expect(page.getByTestId('fallback-banner')).toHaveCount(0);
  await page.getByTestId('prompt').fill('ROMEO:\n');
  await page.getByTestId('max-tokens').fill('24');
  await page.getByTestId('generate').click();
  const stats = page.getByTestId('gen-stats');
  await expect(stats).toBeVisible({ timeout: 120_000 });
  await expect(stats).toContainText('WebGPU');
  await expect(stats).toContainText('tok/s');
  const out = await page.getByTestId('model-output').last().innerText();
  expect(out.length).toBeGreaterThan(10);
});

test('stop button cancels generation', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByTestId('backend-badge')).toHaveAttribute('data-backend', 'webgpu', { timeout: 60_000 });
  await page.getByTestId('max-tokens').fill('250');
  await page.getByTestId('generate').click();
  await page.waitForTimeout(1500);
  await page.getByTestId('stop').click();
  await expect(page.getByTestId('gen-stats')).toContainText('stop: cancelled', { timeout: 60_000 });
});

test('CPU fallback is used and clearly reported when WebGPU is unavailable', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined, configurable: true });
  });
  await page.goto('/');
  const badge = page.getByTestId('backend-badge');
  await expect(badge).toHaveAttribute('data-backend', 'cpu', { timeout: 60_000 });
  await expect(badge).toContainText('CPU FALLBACK');
  await expect(page.getByTestId('fallback-banner')).toContainText('not the GPU');
  await page.getByTestId('prompt').fill('JULIET:\n');
  await page.getByTestId('max-tokens').fill('12');
  await page.getByTestId('generate').click();
  const stats = page.getByTestId('gen-stats');
  await expect(stats).toBeVisible({ timeout: 120_000 });
  await expect(stats).toContainText('CPU');
  await expect(stats).not.toContainText('GPU ');
  await page.getByTestId('nav-hardware').click();
  await expect(page.getByTestId('webgpu-unavailable')).toBeVisible();
  await expect(page.getByTestId('executing-on')).toContainText('CPU');
});

test('hardware page reports the real adapter', async ({ page }) => {
  await page.goto('/#hardware');
  await expect(page.getByTestId('adapter-info')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByTestId('executing-on')).toContainText('GPU', { timeout: 60_000 });
  const text = await page.getByTestId('adapter-info').innerText();
  console.log(text);
  expect(text).toMatch(/Vendor/);
});

test('model manager shows metadata and can unload / reload on CPU', async ({ page }) => {
  await page.goto('/#models');
  await expect(page.getByTestId('param-count')).toHaveText('5,322,240', { timeout: 60_000 });
  await page.getByTestId('unload').click();
  await expect(page.getByTestId('backend-badge')).toHaveAttribute('data-backend', 'none');
  await page.getByTestId('backend-select').selectOption('cpu');
  await page.getByTestId('load-tiny-shakespeare').click();
  await expect(page.getByTestId('backend-badge')).toContainText('CPU (selected)', { timeout: 60_000 });
});

test('studio exposes per-token candidates and the interpret page renders attention and the logit lens', async ({ page }) => {
  await page.goto('/?autotune=0');
  await expect(page.getByTestId('backend-badge')).toHaveAttribute('data-backend', 'webgpu', { timeout: 60_000 });
  await page.getByTestId('temperature').fill('0');
  await page.getByTestId('max-tokens').fill('12');
  await page.getByTestId('generate').click();
  await expect(page.getByTestId('gen-stats')).toBeVisible({ timeout: 120_000 });
  await page.locator('.tok').nth(3).click();
  const insp = page.getByTestId('inspector');
  await expect(insp).toContainText('probability');
  await expect(insp.locator('.cand .lbl')).toHaveCount(10);
  await expect(insp.locator('.cand .lbl.chosen')).toHaveCount(1);
  await page.getByTestId('nav-interpret').click();
  await expect(page.getByTestId('logit-lens')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByTestId('logit-lens').locator('tbody tr')).toHaveCount(5); // embedding + 4 layers
  await expect(page.getByTestId('attn-matrix').locator('canvas')).toBeVisible();
});

test('benchmark lab shows recorded runs, clearly labelled', async ({ page }) => {
  await page.goto('/?autotune=0#bench');
  await page.getByTestId('recorded-model').click();
  await expect(page.getByTestId('recorded-banner')).toContainText('recorded');
  await expect(page.getByTestId('bench-chart')).toContainText('tok/s');
});

test('Qwen3 page shows the recorded validation and benchmark of the NumPy engine', async ({ page }) => {
  await page.goto('/?autotune=0#qwen3');
  const stats = page.getByTestId('qwen3-stats');
  await expect(stats).toContainText('×10⁻⁵');
  await expect(stats).toContainText('100%');
  await expect(page.getByTestId('qwen3-validation').locator('tbody tr')).toHaveCount(4);
  await expect(page.getByTestId('qwen3-validation')).toContainText('identical');
  await expect(page.getByTestId('qwen3-bench')).toContainText('tok/s');
});
