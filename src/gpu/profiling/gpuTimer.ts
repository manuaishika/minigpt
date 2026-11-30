/**
 * GPU timing via timestamp queries (feature 'timestamp-query').
 *
 * Each measured compute pass writes a begin/end timestamp pair. Results are
 * resolved into a buffer, copied to a mappable staging buffer and converted
 * to milliseconds. Note: browsers may quantize timestamps (Chrome rounds to
 * 100 µs unless launched with --enable-webgpu-developer-features), so
 * per-kernel numbers for very short kernels are coarse; totals over a whole
 * forward pass are much more reliable.
 *
 * When the feature is absent, callers must fall back to wall-clock timing and
 * label it as such — never as GPU execution time.
 */
export class GpuTimer {
  readonly capacity: number;
  private readonly querySet: GPUQuerySet;
  private readonly resolveBuf: GPUBuffer;
  private readonly readBuf: GPUBuffer;
  private used = 0;
  private labels: string[] = [];

  constructor(private readonly device: GPUDevice, maxPasses = 512) {
    this.capacity = maxPasses;
    this.querySet = device.createQuerySet({ type: 'timestamp', count: maxPasses * 2, label: 'gpu-timer' });
    this.resolveBuf = device.createBuffer({ size: maxPasses * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: 'gpu-timer.resolve' });
    this.readBuf = device.createBuffer({ size: maxPasses * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'gpu-timer.read' });
  }

  static supported(device: GPUDevice): boolean {
    return device.features.has('timestamp-query');
  }

  reset(): void {
    this.used = 0;
    this.labels = [];
  }

  /** Timestamp writes for a new pass, or undefined if capacity is exhausted. */
  passWrites(label: string): GPUComputePassTimestampWrites | undefined {
    if (this.used >= this.capacity) return undefined;
    const i = this.used++;
    this.labels.push(label);
    return { querySet: this.querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 };
  }

  /** Record the resolve + copy; call after the last measured pass, before finish(). */
  resolve(encoder: GPUCommandEncoder): void {
    if (!this.used) return;
    encoder.resolveQuerySet(this.querySet, 0, this.used * 2, this.resolveBuf, 0);
    encoder.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, this.used * 16);
  }

  /** Map and read results after the submit. Returns per-pass durations in ms. */
  async read(): Promise<{ label: string; ms: number }[]> {
    if (!this.used) return [];
    await this.readBuf.mapAsync(GPUMapMode.READ, 0, this.used * 16);
    const t = new BigUint64Array(this.readBuf.getMappedRange(0, this.used * 16).slice(0));
    this.readBuf.unmap();
    const out = this.labels.map((label, i) => {
      const d = t[2 * i + 1] - t[2 * i];
      return { label, ms: Number(d < 0n ? 0n : d) / 1e6 };
    });
    this.reset();
    return out;
  }

  destroy(): void {
    this.querySet.destroy();
    this.resolveBuf.destroy();
    this.readBuf.destroy();
  }
}
