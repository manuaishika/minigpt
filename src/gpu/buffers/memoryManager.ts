/**
 * GPU memory manager: every buffer the engine creates goes through here so that
 *   - allocations are tracked per category (weights / activations / kv-cache / scratch / staging),
 *   - a budget is enforced *before* allocating (integrated GPUs share system RAM),
 *   - out-of-memory and validation errors are surfaced as exceptions, and
 *   - everything can be released at once when a model is unloaded.
 */
import { GpuError, type GpuRuntime } from '../runtime/gpuRuntime';

export type BufferCategory = 'weights' | 'activations' | 'kv-cache' | 'scratch' | 'staging' | 'uniforms';

export class BudgetExceededError extends Error {}

export interface Allocation {
  buffer: GPUBuffer;
  label: string;
  category: BufferCategory;
  size: number;
}

/** Conservative default: 1 GiB or the device's max buffer size, whichever is smaller. */
export const DEFAULT_BUDGET_BYTES = 1024 * 1024 * 1024;

export class GpuMemoryManager {
  private readonly allocations = new Map<GPUBuffer, Allocation>();
  constructor(
    private readonly runtime: GpuRuntime,
    public budgetBytes = DEFAULT_BUDGET_BYTES,
  ) {}

  get device(): GPUDevice {
    return this.runtime.device;
  }

  totalBytes(category?: BufferCategory): number {
    let s = 0;
    for (const a of this.allocations.values()) if (!category || a.category === category) s += a.size;
    return s;
  }

  byCategory(): Record<BufferCategory, number> {
    const out: Record<BufferCategory, number> = { weights: 0, activations: 0, 'kv-cache': 0, scratch: 0, staging: 0, uniforms: 0 };
    for (const a of this.allocations.values()) out[a.category] += a.size;
    return out;
  }

  list(): Allocation[] {
    return [...this.allocations.values()];
  }

  /** Throws BudgetExceededError if `bytes` more would exceed the budget. */
  ensureFits(bytes: number, what: string): void {
    const after = this.totalBytes() + bytes;
    if (after > this.budgetBytes) {
      throw new BudgetExceededError(
        `${what} needs ${(bytes / 2 ** 20).toFixed(1)} MiB; total would be ${(after / 2 ** 20).toFixed(1)} MiB, budget is ${(this.budgetBytes / 2 ** 20).toFixed(1)} MiB`,
      );
    }
  }

  /** Synchronous allocation (budget-checked). Errors surface via uncapturederror; use allocateChecked for OOM detection. */
  allocate(label: string, category: BufferCategory, size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const aligned = Math.max(16, Math.ceil(size / 16) * 16);
    if (aligned > this.device.limits.maxBufferSize) {
      throw new BudgetExceededError(`${label}: ${aligned} bytes exceeds device maxBufferSize ${this.device.limits.maxBufferSize}`);
    }
    this.ensureFits(aligned, label);
    const buffer = this.device.createBuffer({ label, size: aligned, usage });
    this.allocations.set(buffer, { buffer, label, category, size: aligned });
    return buffer;
  }

  /** Allocation inside error scopes: throws GpuError('out-of-memory') if the driver refuses. */
  async allocateChecked(label: string, category: BufferCategory, size: number, usage: GPUBufferUsageFlags): Promise<GPUBuffer> {
    let buf: GPUBuffer | undefined;
    try {
      return await this.runtime.checked(`allocate ${label}`, () => (buf = this.allocate(label, category, size, usage)));
    } catch (e) {
      if (buf && e instanceof GpuError) this.release(buf);
      throw e;
    }
  }

  /** Allocate and fill a storage buffer from host data. */
  upload(label: string, category: BufferCategory, data: ArrayBufferView, extraUsage: GPUBufferUsageFlags = 0): GPUBuffer {
    const buf = this.allocate(label, category, data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage);
    const padded = data.byteLength % 4 === 0 ? data : padTo4(data);
    this.device.queue.writeBuffer(buf, 0, padded.buffer, padded.byteOffset, padded.byteLength);
    return buf;
  }

  release(buffer: GPUBuffer): void {
    if (this.allocations.delete(buffer)) buffer.destroy();
  }

  releaseAll(category?: BufferCategory): void {
    for (const a of [...this.allocations.values()]) if (!category || a.category === category) this.release(a.buffer);
  }
}

function padTo4(data: ArrayBufferView): Uint8Array {
  const out = new Uint8Array(Math.ceil(data.byteLength / 4) * 4);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  return out;
}
