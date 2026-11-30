/**
 * Owns the active backend. Responsibilities:
 *   - initialise WebGPU and expose the capability report,
 *   - create the GPU engine, or the CPU engine when WebGPU is unavailable /
 *     fails (recorded in `fallbackReason`, always shown in the UI),
 *   - recover from GPU device loss by re-creating the device and re-uploading
 *     the weights (kept in host memory); if that fails, fall back to CPU
 *     explicitly, never silently.
 */
import { CpuEngine } from '../cpu/reference/cpuEngine';
import { GpuEngine, type GpuEngineOptions } from '../gpu/model/gpuEngine';
import { type CapabilityReport, GpuRuntime, type RuntimeOptions, unavailableReport } from '../gpu/runtime/gpuRuntime';
import { type TuneResult, autotune } from '../gpu/tuning/autotune';
import type { InferenceEngine } from './engine';
import type { LoadedModel } from './model/modelFormat';
import { ByteBPETokenizer, type TokenizerJson } from './tokenizer/bpe';

export type ManagerStatus = 'idle' | 'initializing' | 'loading' | 'ready' | 'recovering' | 'error';

export interface ManagerState {
  status: ManagerStatus;
  capability: CapabilityReport | null;
  backend: 'webgpu' | 'cpu' | null;
  fallbackReason: string | null;
  model: LoadedModel | null;
  engine: InferenceEngine | null;
  tokenizer: ByteBPETokenizer | null;
  error: string | null;
  deviceLostCount: number;
  tuning: TuneResult | null;
  log: string[];
}

export class EngineManager {
  state: ManagerState = {
    status: 'idle', capability: null, backend: null, fallbackReason: null, model: null, engine: null, tokenizer: null, error: null, deviceLostCount: 0, tuning: null, log: [],
  };
  runtime: GpuRuntime | null = null;
  gpuOptions: Partial<GpuEngineOptions> = {};
  /** Measure kernel configurations on this GPU before building the engine (cached per adapter). */
  autotune = false;
  runtimeOptions: RuntimeOptions = {};
  /** Tokens currently held in the engine KV cache (for prefix reuse). */
  cache = { tokens: [] as number[] };
  private listeners = new Set<(s: ManagerState) => void>();

  subscribe(fn: (s: ManagerState) => void): () => void {
    this.listeners.add(fn);
    fn(this.state);
    return () => this.listeners.delete(fn);
  }

  private set(patch: Partial<ManagerState>, logLine?: string): void {
    const log = logLine ? [...this.state.log, `${new Date().toISOString().slice(11, 19)} ${logLine}`].slice(-200) : this.state.log;
    this.state = { ...this.state, ...patch, log };
    for (const l of this.listeners) l(this.state);
  }

  /** Acquire a WebGPU device (idempotent). Returns null, with a reason recorded, if unavailable. */
  async initGpu(): Promise<GpuRuntime | null> {
    if (this.runtime && !this.runtime.lost) return this.runtime;
    this.set({ status: 'initializing' }, 'requesting WebGPU adapter');
    try {
      const rt = await GpuRuntime.create(this.runtimeOptions);
      rt.onLost((info) => void this.handleDeviceLost(rt, info));
      rt.onError((msg) => this.set({}, `GPU error: ${msg}`));
      this.runtime = rt;
      this.set({ capability: rt.report, status: this.state.engine ? 'ready' : 'idle' }, `WebGPU device ready: ${rt.report.adapter?.vendor} ${rt.report.adapter?.architecture}`);
      return rt;
    } catch (e) {
      const reason = (e as Error).message;
      this.set({ capability: unavailableReport(reason), status: this.state.engine ? 'ready' : 'idle' }, `WebGPU unavailable: ${reason}`);
      return null;
    }
  }

  async load(model: LoadedModel, prefer: 'webgpu' | 'cpu' = 'webgpu'): Promise<void> {
    this.unload();
    this.set({ status: 'loading', model, error: null }, `loading model ${model.manifest.name} (${prefer})`);
    let tokenizer: ByteBPETokenizer | null = null;
    try {
      tokenizer = model.tokenizerJson ? new ByteBPETokenizer(model.tokenizerJson as TokenizerJson) : null;
    } catch (e) {
      this.set({ status: 'error', error: `tokenizer: ${(e as Error).message}` });
      throw e;
    }
    if (prefer === 'webgpu') {
      const rt = await this.initGpu();
      if (rt) {
        try {
          const engine = await GpuEngine.create(rt, model, await this.tunedOptions(rt, model));
          this.set({ status: 'ready', engine, backend: 'webgpu', fallbackReason: null, tokenizer }, `GPU engine ready: ${engine.description}`);
          return;
        } catch (e) {
          this.set({}, `GPU engine creation failed: ${(e as Error).message}`);
          return this.useCpu(model, tokenizer, `GPU engine creation failed: ${(e as Error).message}`);
        }
      }
      return this.useCpu(model, tokenizer, `WebGPU unavailable: ${this.state.capability?.reason ?? 'unknown'}`);
    }
    return this.useCpu(model, tokenizer, null);
  }

  private async tunedOptions(rt: GpuRuntime, model: LoadedModel): Promise<Partial<GpuEngineOptions>> {
    if (!this.autotune) {
      this.set({ tuning: null });
      return this.gpuOptions;
    }
    const format = this.gpuOptions.weightFormat ?? 'f32';
    this.set({}, 'autotuning kernel configurations on this GPU…');
    try {
      const t = await autotune(rt, model.config, format, { onProgress: (m) => this.set({}, `autotune: ${m}`) });
      this.set({ tuning: t }, `autotune ${t.fromCache ? '(cached)' : `(${t.measurements.length} configs measured, ${t.timing})`}: kernels decode=${t.kernels.decode} lm_head=${t.kernels.lmHead} prefill=${t.kernels.prefill}; matvec ${t.matvec.WG_X}x${t.matvec.WG_Y}, lm_head ${t.matvecBT.WG_X}x${t.matvecBT.WG_Y}, tiled ${t.tiled.WG_X}x${t.tiled.WG_Y} r${t.tiled.TM}x${t.tiled.TN} bk${t.tiled.BK}`);
      const tuned: Partial<GpuEngineOptions> = { ...this.gpuOptions, matvec: t.matvec, matvecBT: t.matvecBT, tiled: t.tiled };
      if ((this.gpuOptions.matmul ?? 'auto') === 'auto') tuned.autoKernels = t.kernels;
      return tuned;
    } catch (e) {
      this.set({ tuning: null }, `autotune failed, using defaults: ${(e as Error).message}`);
      return this.gpuOptions;
    }
  }

  private useCpu(model: LoadedModel, tokenizer: ByteBPETokenizer | null, fallbackReason: string | null): void {
    const engine = new CpuEngine(model);
    this.set({ status: 'ready', engine, backend: 'cpu', fallbackReason, tokenizer }, fallbackReason ? `CPU FALLBACK active: ${fallbackReason}` : 'CPU engine selected');
  }

  /** Rebuild the current engine (e.g. after changing GPU options). */
  async reload(prefer?: 'webgpu' | 'cpu'): Promise<void> {
    const m = this.state.model;
    if (m) await this.load(m, prefer ?? this.state.backend ?? 'webgpu');
  }

  private async handleDeviceLost(rt: GpuRuntime, info: GPUDeviceLostInfo): Promise<void> {
    if (rt !== this.runtime) return;
    this.runtime = null;
    const wasGpu = this.state.backend === 'webgpu';
    this.set({ deviceLostCount: this.state.deviceLostCount + 1 }, `GPU device lost (${info.reason}): ${info.message}`);
    if (info.reason === 'destroyed' && !wasGpu) return;
    if (!wasGpu || !this.state.model) return;
    this.state.engine?.dispose();
    this.cache.tokens = [];
    this.set({ status: 'recovering', engine: null }, 'attempting GPU recovery: new device + weight re-upload');
    try {
      const nrt = await this.initGpu();
      if (!nrt) throw new Error(this.state.capability?.reason ?? 'no adapter');
      const engine = await GpuEngine.create(nrt, this.state.model, await this.tunedOptions(nrt, this.state.model));
      this.set({ status: 'ready', engine, backend: 'webgpu', fallbackReason: null }, 'GPU recovered after device loss');
    } catch (e) {
      this.useCpu(this.state.model, this.state.tokenizer, `GPU device lost and recovery failed: ${(e as Error).message}`);
    }
  }

  unload(): void {
    this.state.engine?.dispose();
    this.cache.tokens = [];
    this.set({ engine: null, backend: null, model: null, tokenizer: null, fallbackReason: null, status: 'idle' }, this.state.model ? `unloaded ${this.state.model.manifest.name}` : undefined);
  }
}
