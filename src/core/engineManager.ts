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
import { type TuneResult, autotune, cachedTune } from '../gpu/tuning/autotune';
import type { InferenceEngine } from './engine';
import { type LoadedModel, loadModelFromUrl } from './model/modelFormat';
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
  /** Kernel autotuning state: off, running in the background, or which source the active config came from. */
  tuningStatus: 'off' | 'running' | 'cached' | 'measured' | 'defaults' | 'failed';
  tuningProgress: number | null;
  /** Boot / load progress shown while no engine is ready. */
  boot: { phase: string; progress: number | null } | null;
  log: string[];
}

export class EngineManager {
  state: ManagerState = {
    status: 'idle', capability: null, backend: null, fallbackReason: null, model: null, engine: null, tokenizer: null, error: null, deviceLostCount: 0, tuning: null, tuningStatus: 'off', tuningProgress: null, boot: null, log: [],
  };
  runtime: GpuRuntime | null = null;
  gpuOptions: Partial<GpuEngineOptions> = {};
  /** Measure kernel configurations on this GPU before building the engine (cached per adapter). */
  autotune = false;
  runtimeOptions: RuntimeOptions = {};
  /** Tokens currently held in the engine KV cache (for prefix reuse). */
  cache = { tokens: [] as number[] };
  /** Set by the UI while a generation runs; engine hot-swaps wait for it to clear. */
  busy = false;
  /** Resolves when background autotuning (if any) has finished and been applied. */
  tuningDone: Promise<void> = Promise.resolve();
  private loadSeq = 0;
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

  /** Download a model (with progress in `state.boot`) and load it. */
  async loadUrl(url: string, prefer: 'webgpu' | 'cpu' = 'webgpu'): Promise<void> {
    this.set({ boot: { phase: 'Downloading model', progress: 0 } }, `fetching ${url}`);
    try {
      const model = await loadModelFromUrl(url, (p) => {
        if (p.phase === 'weights') this.set({ boot: { phase: `Downloading weights · ${(p.total / 2 ** 20).toFixed(1)} MiB`, progress: p.loaded / p.total } });
        else if (p.phase === 'tokenizer') this.set({ boot: { phase: 'Loading tokenizer', progress: null } });
      });
      this.set({}, `downloaded ${model.manifest.name}: ${(model.manifest.weights.byteLength / 2 ** 20).toFixed(1)} MiB`);
      await this.load(model, prefer);
    } catch (e) {
      this.set({ boot: null, status: 'error', error: `model load failed: ${(e as Error).message}` });
      throw e;
    }
  }

  async load(model: LoadedModel, prefer: 'webgpu' | 'cpu' = 'webgpu'): Promise<void> {
    this.unload();
    const seq = ++this.loadSeq;
    this.set({ status: 'loading', model, error: null }, `loading model ${model.manifest.name} (${prefer})`);
    let tokenizer: ByteBPETokenizer | null = null;
    try {
      tokenizer = model.tokenizerJson ? new ByteBPETokenizer(model.tokenizerJson as TokenizerJson) : null;
    } catch (e) {
      this.set({ status: 'error', error: `tokenizer: ${(e as Error).message}` });
      throw e;
    }
    if (prefer === 'webgpu') {
      this.set({ boot: { phase: 'Acquiring WebGPU device', progress: null } });
      const rt = await this.initGpu();
      if (rt) {
        try {
          this.set({ boot: { phase: 'Uploading weights · compiling WGSL pipelines', progress: null } });
          const t0 = performance.now();
          const { options, needsTuning } = this.startupOptions(rt, model);
          const engine = await GpuEngine.create(rt, model, options);
          this.set({ status: 'ready', engine, backend: 'webgpu', fallbackReason: null, tokenizer, boot: null }, `GPU engine ready in ${(performance.now() - t0).toFixed(0)} ms: ${engine.description}`);
          if (needsTuning) this.tuningDone = this.backgroundTune(rt, model, seq);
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

  private applyTune(t: TuneResult): Partial<GpuEngineOptions> {
    const tuned: Partial<GpuEngineOptions> = { ...this.gpuOptions, matvec: t.matvec, matvecBT: t.matvecBT, tiled: t.tiled };
    if ((this.gpuOptions.matmul ?? 'auto') === 'auto') tuned.autoKernels = t.kernels;
    return tuned;
  }

  private describeTune(t: TuneResult): string {
    return `kernels decode=${t.kernels.decode} lm_head=${t.kernels.lmHead} prefill=${t.kernels.prefill}; matvec ${t.matvec.WG_X}x${t.matvec.WG_Y}, lm_head ${t.matvecBT.WG_X}x${t.matvecBT.WG_Y}, tiled ${t.tiled.WG_X}x${t.tiled.WG_Y} r${t.tiled.TM}x${t.tiled.TN} bk${t.tiled.BK}`;
  }

  /** Options for the first engine: cached tuning if available, otherwise defaults (tuning then runs in the background). */
  private startupOptions(rt: GpuRuntime, model: LoadedModel): { options: Partial<GpuEngineOptions>; needsTuning: boolean } {
    if (!this.autotune) {
      this.set({ tuning: null, tuningStatus: 'off' });
      return { options: this.gpuOptions, needsTuning: false };
    }
    const hit = cachedTune(rt, model.config, this.gpuOptions.weightFormat ?? 'f32');
    if (hit) {
      this.set({ tuning: hit, tuningStatus: 'cached' }, `autotune (cached for this GPU): ${this.describeTune(hit)}`);
      return { options: this.applyTune(hit), needsTuning: false };
    }
    this.set({ tuning: null, tuningStatus: 'defaults' }, 'no cached kernel tuning for this GPU: starting with defaults, tuning in background');
    return { options: this.gpuOptions, needsTuning: true };
  }

  /** Measure kernel configs while the default engine is usable, then hot-swap when no generation is running. */
  private async backgroundTune(rt: GpuRuntime, model: LoadedModel, seq: number): Promise<void> {
    this.set({ tuningStatus: 'running', tuningProgress: 0 }, 'autotuning kernel configurations on this GPU (background)…');
    let t: TuneResult;
    try {
      t = await autotune(rt, model.config, this.gpuOptions.weightFormat ?? 'f32', {
        onProgress: (m) => this.set({}, `autotune: ${m}`),
        onStep: (d, n) => this.set({ tuningProgress: d / n }),
      });
    } catch (e) {
      this.set({ tuningStatus: 'failed', tuningProgress: null }, `autotune failed, keeping defaults: ${(e as Error).message}`);
      return;
    }
    while (this.busy) await new Promise((r) => setTimeout(r, 100));
    if (seq !== this.loadSeq || this.state.backend !== 'webgpu' || rt !== this.runtime) return; // model changed meanwhile
    try {
      const engine = await GpuEngine.create(rt, model, this.applyTune(t));
      while (this.busy) await new Promise((r) => setTimeout(r, 100));
      if (seq !== this.loadSeq) {
        engine.dispose();
        return;
      }
      this.state.engine?.dispose();
      this.cache.tokens = [];
      this.set({ engine, tuning: t, tuningStatus: 'measured', tuningProgress: null }, `autotune (${t.measurements.length} configs measured, ${t.timing}) applied: ${this.describeTune(t)}`);
    } catch (e) {
      this.set({ tuningStatus: 'failed', tuningProgress: null }, `tuned engine creation failed, keeping defaults: ${(e as Error).message}`);
    }
  }

  private useCpu(model: LoadedModel, tokenizer: ByteBPETokenizer | null, fallbackReason: string | null): void {
    const engine = new CpuEngine(model);
    this.set({ status: 'ready', engine, backend: 'cpu', fallbackReason, tokenizer, boot: null, tuningStatus: 'off' }, fallbackReason ? `CPU FALLBACK active: ${fallbackReason}` : 'CPU engine selected');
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
      const engine = await GpuEngine.create(nrt, this.state.model, this.startupOptions(nrt, this.state.model).options);
      this.set({ status: 'ready', engine, backend: 'webgpu', fallbackReason: null }, 'GPU recovered after device loss');
    } catch (e) {
      this.useCpu(this.state.model, this.state.tokenizer, `GPU device lost and recovery failed: ${(e as Error).message}`);
    }
  }

  unload(): void {
    this.loadSeq++;
    this.state.engine?.dispose();
    this.cache.tokens = [];
    this.set({ engine: null, backend: null, model: null, tokenizer: null, fallbackReason: null, status: 'idle' }, this.state.model ? `unloaded ${this.state.model.manifest.name}` : undefined);
  }
}
