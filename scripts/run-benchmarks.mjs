#!/usr/bin/env node
/**
 * Runs the in-browser benchmark suite headlessly and writes results to
 * benchmarks/results/<adapter>-<timestamp>.{json,csv}.
 *
 *   npm run bench                         # software adapter (SwiftShader), quick
 *   IRIS_GPU=hardware npm run bench -- --full   # your real GPU (e.g. Intel Iris Xe), full suite
 *   IRIS_BROWSER_CHANNEL=chrome ...       # use installed Google Chrome
 *   --suites=model,matmul                 # subset of: model, matmul, attention, kernel-profile
 *
 * The page is served by a temporary Vite dev server.
 */
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { chromium } from '@playwright/test';

const full = process.argv.includes('--full');
const suitesArg = process.argv.find((a) => a.startsWith('--suites='));
const suites = suitesArg ? suitesArg.slice(9).split(',') : undefined;
const hardware = process.env.IRIS_GPU === 'hardware';
const port = 5191;
const args = hardware
  ? ['--enable-unsafe-webgpu', '--enable-webgpu-developer-features']
  : ['--enable-unsafe-webgpu', '--enable-webgpu-developer-features', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'];

const server = spawn(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['vite', '--port', String(port), '--strictPort'], { stdio: 'pipe', shell: process.platform === 'win32' });
const stop = () => server.kill();
process.on('exit', stop);

async function waitForServer() {
  for (let i = 0; i < 120; i++) {
    try {
      const r = await fetch(`http://localhost:${port}/harness.html`);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error('vite dev server did not start');
}

try {
  await waitForServer();
  const browser = await chromium.launch({ args, channel: process.env.IRIS_BROWSER_CHANNEL || undefined, headless: process.env.HEADED ? false : true });
  const page = await browser.newPage();
  page.on('console', (m) => m.type() === 'log' && console.log(m.text()));
  await page.goto(`http://localhost:${port}/harness.html`);
  await page.waitForSelector('body[data-ready="1"]');
  console.log(`running ${full ? 'full' : 'quick'} benchmark suite (${hardware ? 'hardware GPU' : 'software adapter'})…`);
  const { report, csv } = await page.evaluate(async ({ quick, suites }) => {
    const { iris } = window;
    const rt = await iris.GpuRuntime.create();
    const model = await iris.loadModelFromUrl('/models/tiny-shakespeare/');
    const report = await iris.runBenchmarkSuite(rt, model, { quick, suites, onProgress: (m) => console.log(m) });
    return { report, csv: iris.reportToCsv(report) };
  }, { quick: !full, suites });
  await browser.close();
  const adapter = `${report.device.adapter?.vendor ?? 'none'}-${report.device.adapter?.architecture ?? 'none'}`.replace(/[^a-z0-9-]+/gi, '_');
  const dir = join('benchmarks', 'results');
  mkdirSync(dir, { recursive: true });
  const stamp = report.generatedAt.replace(/[:.]/g, '-');
  const base = join(dir, `${adapter}-${full ? 'full' : 'quick'}${suites ? '-' + suites.join('+') : ''}-${stamp}`);
  writeFileSync(`${base}.json`, JSON.stringify(report, null, 1));
  writeFileSync(`${base}.csv`, csv);
  console.log(`wrote ${base}.json and ${base}.csv`);
} finally {
  stop();
}
