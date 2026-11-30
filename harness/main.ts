/**
 * Exposes engine modules on `window.iris` for Playwright browser tests.
 * Contains no test logic of its own beyond what the app also ships
 * (src/gpu/selftest is also runnable from the app's Hardware tab).
 */
import { CpuEngine } from '../src/cpu/reference/cpuEngine';
import { EngineManager } from '../src/core/engineManager';
import { generate } from '../src/core/generation/generator';
import { loadModelFromUrl } from '../src/core/model/modelFormat';
import { ByteBPETokenizer } from '../src/core/tokenizer/bpe';
import { GpuEngine, BASELINE_OPTIONS, OPTIMIZED_OPTIONS } from '../src/gpu/model/gpuEngine';
import { GpuRuntime } from '../src/gpu/runtime/gpuRuntime';
import { SELF_TESTS, runSelfTests } from '../src/gpu/selftest/gpuSelfTest';
import { reportToCsv, runBenchmarkSuite } from '../src/benchmark/suite';

const iris = { GpuRuntime, GpuEngine, CpuEngine, EngineManager, loadModelFromUrl, ByteBPETokenizer, generate, runSelfTests, SELF_TESTS, BASELINE_OPTIONS, OPTIMIZED_OPTIONS, runBenchmarkSuite, reportToCsv };
(window as unknown as { iris: typeof iris }).iris = iris;
document.getElementById('log')!.textContent += '\nready';
document.body.dataset.ready = '1';
export type Iris = typeof iris;
