import { defineConfig } from '@playwright/test';

/**
 * Browser tests run real WGSL kernels through WebGPU in Chromium.
 *
 *   IRIS_GPU=software (default): SwiftShader software Vulkan adapter (works in CI / headless Linux).
 *   IRIS_GPU=hardware          : the machine's real GPU (e.g. Intel Iris Xe via D3D12 on Windows).
 *   IRIS_BROWSER_CHANNEL=chrome: use the installed Google Chrome instead of Playwright's Chromium.
 */
const hardware = process.env.IRIS_GPU === 'hardware';
const gpuArgs = hardware
  ? ['--enable-unsafe-webgpu', '--enable-webgpu-developer-features']
  : ['--enable-unsafe-webgpu', '--enable-webgpu-developer-features', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'];

export default defineConfig({
  testDir: 'tests/browser',
  timeout: 10 * 60_000,
  expect: { timeout: 30_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list'], ['json', { outputFile: 'test-results/browser-results.json' }]],
  use: {
    baseURL: 'http://localhost:5179',
    trace: 'off',
    channel: process.env.IRIS_BROWSER_CHANNEL || undefined,
    launchOptions: { args: gpuArgs },
  },
  webServer: {
    command: 'npx vite --port 5179 --strictPort',
    url: 'http://localhost:5179/harness.html',
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
