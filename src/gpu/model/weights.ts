/**
 * Weight upload in the engine's storage formats.
 *
 *   f32        4 bytes/weight
 *   f16        2 bytes/weight, IEEE half pairs packed in u32 (read with unpack2x16float; portable)
 *   f16native  same bytes as f16, read via `array<f16>` (requires 'shader-f16')
 *   int8       1 byte/weight + one f32 scale per output feature (symmetric, q = round(w / s), s = max|w| / 127)
 *
 * Only the large matrices (c_attn, c_proj, c_fc, mlp.c_proj, wte) use reduced
 * precision. LayerNorm parameters, biases and wpe always stay f32. Activations,
 * accumulations and the KV cache are always f32.
 */
import { LoadedModel, f32ToHalfArray } from '../../core/model/modelFormat';
import type { GpuMemoryManager } from '../buffers/memoryManager';
import type { WeightBuffer } from '../kernels/kernels';
import type { WeightFormat } from '../pipelines/shaderTemplate';

/** Bytes needed on the GPU for a [rows, cols] matrix in a format. */
export function matrixBytes(rows: number, cols: number, format: WeightFormat): number {
  const n = rows * cols;
  switch (format) {
    case 'f32': return n * 4;
    case 'f16':
    case 'f16native': return Math.ceil((n * 2) / 4) * 4;
    case 'int8': return Math.ceil(n / 4) * 4; // plus one f32 scale per output feature
  }
}

/**
 * Symmetric int8 quantization with one scale per output feature.
 * `axis` = 'col': matrix is [K, N] (y = x W), scale per column n.
 * `axis` = 'row': matrix is [N, K] (transposed use, e.g. wte), scale per row n.
 */
export function quantizeInt8(w: Float32Array, rows: number, cols: number, axis: 'row' | 'col'): { q: Int8Array; scales: Float32Array } {
  const nOut = axis === 'col' ? cols : rows;
  const maxAbs = new Float32Array(nOut);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const o = axis === 'col' ? c : r;
      const a = Math.abs(w[r * cols + c]);
      if (a > maxAbs[o]) maxAbs[o] = a;
    }
  }
  const scales = Float32Array.from(maxAbs, (m) => (m > 0 ? m / 127 : 1));
  const q = new Int8Array(w.length);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const s = scales[axis === 'col' ? c : r];
      q[r * cols + c] = Math.max(-127, Math.min(127, Math.round(w[r * cols + c] / s)));
    }
  }
  return { q, scales };
}

export function dequantizeInt8(q: Int8Array, scales: Float32Array, rows: number, cols: number, axis: 'row' | 'col'): Float32Array {
  const out = new Float32Array(q.length);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[r * cols + c] = q[r * cols + c] * scales[axis === 'col' ? c : r];
  return out;
}

/** Upload a matrix given as float32 data. */
export function uploadMatrixF32Data(
  mm: GpuMemoryManager, label: string, data: Float32Array, rows: number, cols: number, format: WeightFormat, axis: 'row' | 'col',
): WeightBuffer {
  switch (format) {
    case 'f32':
      return { format, shape: [rows, cols], buffer: mm.upload(label, 'weights', data) };
    case 'f16':
    case 'f16native':
      return { format, shape: [rows, cols], buffer: mm.upload(label, 'weights', f32ToHalfArray(data)) };
    case 'int8': {
      const { q, scales } = quantizeInt8(data, rows, cols, axis);
      return { format, shape: [rows, cols], buffer: mm.upload(label, 'weights', q), scales: mm.upload(`${label}.scales`, 'weights', scales) };
    }
  }
}

/** Upload a model tensor; uses the stored f16 bits directly when possible (no double rounding). */
export function uploadModelMatrix(mm: GpuMemoryManager, model: LoadedModel, name: string, format: WeightFormat, axis: 'row' | 'col'): WeightBuffer {
  const info = model.tensorInfo(name);
  const [rows, cols] = info.shape as [number, number];
  if ((format === 'f16' || format === 'f16native') && info.dtype === 'f16') {
    const raw = model.rawTensor(name).bytes;
    return { format, shape: [rows, cols], buffer: mm.upload(name, 'weights', raw) };
  }
  return uploadMatrixF32Data(mm, name, model.tensorF32(name), rows, cols, format, axis);
}

export function weightFormatBytesPerParam(format: WeightFormat): number {
  return format === 'f32' ? 4 : format === 'int8' ? 1 : 2;
}
