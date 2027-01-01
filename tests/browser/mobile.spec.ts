/**
 * Phone-sized layout: no page may scroll horizontally, and the token inspector
 * must open as a bottom sheet when a token is tapped.
 */
import { expect, test } from '@playwright/test';

test.use({
  viewport: { width: 393, height: 852 },
  isMobile: true,
  hasTouch: true,
  deviceScaleFactor: 1,
  userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1',
});

const PAGES = ['playground', 'interpret', 'qwen3', 'performance', 'bench', 'hardware', 'arch', 'models'];

test('every page fits a 393px phone screen without horizontal scrolling', async ({ page }) => {
  await page.goto('/?autotune=0');
  await expect(page.getByTestId('backend-badge')).toHaveAttribute('data-backend', 'webgpu', { timeout: 60_000 });
  await page.getByTestId('max-tokens').fill('8');
  await page.getByTestId('generate').tap();
  await expect(page.getByTestId('gen-stats')).toBeVisible({ timeout: 120_000 });
  for (const id of PAGES) {
    await page.evaluate((h) => (location.hash = h), id);
    if (id === 'interpret') await expect(page.getByTestId('logit-lens')).toBeVisible({ timeout: 60_000 });
    if (id === 'bench') {
      await page.getByTestId('recorded-model').tap();
      await expect(page.getByTestId('bench-chart')).toBeVisible();
    }
    await page.waitForTimeout(300);
    const { client, scroll } = await page.evaluate(() => ({ client: document.documentElement.clientWidth, scroll: document.documentElement.scrollWidth }));
    expect(scroll, `page #${id} is ${scroll}px wide on a ${client}px screen`).toBeLessThanOrEqual(client);
  }
  // all tabs reachable from the scrollable tab bar
  for (const id of PAGES) await expect(page.getByTestId(`nav-${id}`)).toBeAttached();
});

test('tapping a token opens the inspector as a bottom sheet', async ({ page }) => {
  await page.goto('/?autotune=0');
  await expect(page.getByTestId('backend-badge')).toHaveAttribute('data-backend', 'webgpu', { timeout: 60_000 });
  await page.getByTestId('max-tokens').fill('10');
  await page.getByTestId('generate').tap();
  await expect(page.getByTestId('gen-stats')).toBeVisible({ timeout: 120_000 });
  const tok = page.locator('.tok').nth(2);
  await tok.scrollIntoViewIfNeeded();
  await tok.tap();
  const sheet = page.getByTestId('inspector');
  await expect(sheet).toHaveClass(/open/);
  expect(await sheet.evaluate((e) => getComputedStyle(e).position)).toBe('fixed');
  const box = (await sheet.boundingBox())!;
  expect(box.y + box.height).toBeGreaterThan(840); // anchored to the bottom of the screen
  await expect(sheet.locator('.cand .lbl')).toHaveCount(10);
  await page.getByTestId('inspector-close').tap();
  await expect(sheet).not.toHaveClass(/open/);
});
