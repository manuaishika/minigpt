/**
 * WebGPU runtime: adapter/device acquisition, capability reporting, error and
 * device-loss handling. Optional features are requested only if the adapter
 * actually exposes them; nothing about the hardware is hard-coded.
 */
export const OPTIONAL_FEATURES = ['shader-f16', 'timestamp-query', 'subgroups'] as const;
export type OptionalFeature = (typeof OPTIONAL_FEATURES)[number];

export interface CapabilityReport {
  available: boolean;
  reason?: string;
  adapter?: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
    isFallbackAdapter: boolean;
    subgroupMinSize?: number;
    subgroupMaxSize?: number;
  };
  adapterFeatures: string[];
  enabledFeatures: string[];
  limits: Record<string, number>;
  userAgent: string;
}

export class WebGPUUnavailableError extends Error {}

export interface RuntimeOptions {
  powerPreference?: GPUPowerPreference;
  /** Features to withhold even if supported (used to test portable code paths). */
  disableFeatures?: string[];
}

const REPORTED_LIMITS = [
  'maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupSizeY', 'maxComputeWorkgroupSizeZ', 'maxComputeWorkgroupsPerDimension',
  'maxStorageBuffersPerShaderStage', 'maxUniformBufferBindingSize', 'minStorageBufferOffsetAlignment', 'minUniformBufferOffsetAlignment',
] as const;

export class GpuRuntime {
  readonly errors: string[] = [];
  lost = false;
  lostReason: string | null = null;
  private lostListeners: ((info: GPUDeviceLostInfo) => void)[] = [];
  private errorListeners: ((msg: string) => void)[] = [];

  private constructor(
    readonly adapter: GPUAdapter,
    readonly device: GPUDevice,
    readonly report: CapabilityReport,
  ) {
    device.lost.then((info) => {
      this.lost = true;
      this.lostReason = `${info.reason}: ${info.message}`;
      for (const l of this.lostListeners) l(info);
    });
    device.addEventListener('uncapturederror', (ev) => {
      const msg = `[uncaptured ${(ev as GPUUncapturedErrorEvent).error.constructor.name}] ${(ev as GPUUncapturedErrorEvent).error.message}`;
      this.errors.push(msg);
      console.error(msg);
      for (const l of this.errorListeners) l(msg);
    });
  }

  static isSupported(): boolean {
    return typeof navigator !== 'undefined' && 'gpu' in navigator && !!navigator.gpu;
  }

  static async create(opts: RuntimeOptions = {}): Promise<GpuRuntime> {
    if (!GpuRuntime.isSupported()) throw new WebGPUUnavailableError('navigator.gpu is not available (browser without WebGPU, or not a secure context)');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: opts.powerPreference ?? 'high-performance' });
    if (!adapter) throw new WebGPUUnavailableError('requestAdapter() returned null: no suitable GPU adapter (blocklisted driver or WebGPU disabled)');
    const disabled = new Set(opts.disableFeatures ?? []);
    const features = OPTIONAL_FEATURES.filter((f) => adapter.features.has(f) && !disabled.has(f)) as GPUFeatureName[];
    // Ask for the adapter's maxima for the limits large models need; defaults are often 128-256 MB.
    const requiredLimits: Record<string, number> = {};
    for (const k of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxStorageBuffersPerShaderStage'] as const) {
      requiredLimits[k] = adapter.limits[k];
    }
    const device = await adapter.requestDevice({ requiredFeatures: features, requiredLimits, label: 'iris-gpt' });
    const info = adapter.info;
    const limits: Record<string, number> = {};
    for (const k of REPORTED_LIMITS) limits[k] = device.limits[k];
    const infoExt = info as GPUAdapterInfo & { subgroupMinSize?: number; subgroupMaxSize?: number; isFallbackAdapter?: boolean };
    const report: CapabilityReport = {
      available: true,
      adapter: {
        vendor: info.vendor || '(not exposed)',
        architecture: info.architecture || '(not exposed)',
        device: info.device || '(not exposed)',
        description: info.description || '(not exposed)',
        isFallbackAdapter: Boolean(infoExt.isFallbackAdapter ?? (adapter as GPUAdapter & { isFallbackAdapter?: boolean }).isFallbackAdapter),
        subgroupMinSize: infoExt.subgroupMinSize,
        subgroupMaxSize: infoExt.subgroupMaxSize,
      },
      adapterFeatures: [...adapter.features].sort(),
      enabledFeatures: [...device.features].sort(),
      limits,
      userAgent: navigator.userAgent,
    };
    return new GpuRuntime(adapter, device, report);
  }

  has(feature: OptionalFeature): boolean {
    return this.device.features.has(feature);
  }

  onLost(fn: (info: GPUDeviceLostInfo) => void): void {
    this.lostListeners.push(fn);
  }

  onError(fn: (msg: string) => void): void {
    this.errorListeners.push(fn);
  }

  /** Run `fn` inside validation + out-of-memory error scopes and throw on any error. */
  async checked<T>(label: string, fn: () => T): Promise<T> {
    this.device.pushErrorScope('out-of-memory');
    this.device.pushErrorScope('validation');
    this.device.pushErrorScope('internal');
    let value: T;
    try {
      value = fn();
    } finally {
      const internal = await this.device.popErrorScope();
      const validation = await this.device.popErrorScope();
      const oom = await this.device.popErrorScope();
      const err = oom ?? validation ?? internal;
      if (err) throw new GpuError(`${label}: ${err.constructor.name}: ${err.message}`, oom ? 'out-of-memory' : validation ? 'validation' : 'internal');
    }
    return value;
  }

  destroy(): void {
    this.device.destroy();
  }
}

export class GpuError extends Error {
  constructor(message: string, readonly kind: 'out-of-memory' | 'validation' | 'internal') {
    super(message);
  }
}

export function unavailableReport(reason: string): CapabilityReport {
  return {
    available: false,
    reason,
    adapterFeatures: [],
    enabledFeatures: [],
    limits: {},
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : 'node',
  };
}
