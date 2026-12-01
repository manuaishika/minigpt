/**
 * CPU reference operators (Float32Array, row-major). Used as the CPU fallback
 * engine and as the in-browser oracle for GPU kernel tests. Validated against
 * the NumPy reference by tests/unit/cpuOps.test.ts.
 *
 * Accumulations use JS doubles (float64) for a tighter reference.
 */

/** C[M,N] = A[M,K] @ B[K,N] (or B^T when transposeB, with B stored [N,K]). */
export function matmul(a: Float32Array, b: Float32Array, M: number, K: number, N: number, transposeB = false, out?: Float32Array): Float32Array {
  const c = out ?? new Float32Array(M * N);
  if (transposeB) {
    for (let m = 0; m < M; m++) {
      const ao = m * K;
      for (let n = 0; n < N; n++) {
        const bo = n * K;
        let s = 0;
        for (let k = 0; k < K; k++) s += a[ao + k] * b[bo + k];
        c[m * N + n] = s;
      }
    }
    return c;
  }
  const acc = new Float64Array(N);
  for (let m = 0; m < M; m++) {
    acc.fill(0);
    for (let k = 0; k < K; k++) {
      const av = a[m * K + k];
      if (av === 0) continue;
      const bo = k * N;
      for (let n = 0; n < N; n++) acc[n] += av * b[bo + n];
    }
    for (let n = 0; n < N; n++) c[m * N + n] = acc[n];
  }
  return c;
}

export function addBias(x: Float32Array, bias: Float32Array, rows: number, cols: number): Float32Array {
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) x[r * cols + c] += bias[c];
  return x;
}

export function add(a: Float32Array, b: Float32Array, out = new Float32Array(a.length)): Float32Array {
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

export function mul(a: Float32Array, b: Float32Array, out = new Float32Array(a.length)): Float32Array {
  for (let i = 0; i < a.length; i++) out[i] = a[i] * b[i];
  return out;
}

export function scale(a: Float32Array, s: number, out = new Float32Array(a.length)): Float32Array {
  for (let i = 0; i < a.length; i++) out[i] = a[i] * s;
  return out;
}

const GELU_C = Math.sqrt(2 / Math.PI);
export function geluScalar(x: number): number {
  return 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
}

export function gelu(x: Float32Array, out = new Float32Array(x.length)): Float32Array {
  for (let i = 0; i < x.length; i++) out[i] = geluScalar(x[i]);
  return out;
}

export function layerNorm(x: Float32Array, gamma: Float32Array, beta: Float32Array, rows: number, cols: number, eps: number, out = new Float32Array(rows * cols)): Float32Array {
  for (let r = 0; r < rows; r++) {
    const o = r * cols;
    let mean = 0;
    for (let c = 0; c < cols; c++) mean += x[o + c];
    mean /= cols;
    let v = 0;
    for (let c = 0; c < cols; c++) v += (x[o + c] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / cols + eps);
    for (let c = 0; c < cols; c++) out[o + c] = (x[o + c] - mean) * inv * gamma[c] + beta[c];
  }
  return out;
}

export function softmaxRows(x: Float32Array, rows: number, cols: number, out = new Float32Array(rows * cols)): Float32Array {
  for (let r = 0; r < rows; r++) {
    const o = r * cols;
    let m = -Infinity;
    for (let c = 0; c < cols; c++) m = Math.max(m, x[o + c]);
    let s = 0;
    for (let c = 0; c < cols; c++) s += Math.exp(x[o + c] - m);
    for (let c = 0; c < cols; c++) out[o + c] = Math.exp(x[o + c] - m) / s;
  }
  return out;
}

/**
 * Causal attention for one head.
 * q: [Tq, hd] for absolute positions pos0..pos0+Tq-1; k, v: [Tk, hd] (Tk >= pos0+Tq).
 * Query i attends keys 0..pos0+i.
 */
export function attentionHead(
  q: Float32Array, k: Float32Array, v: Float32Array, Tq: number, hd: number, pos0: number, out = new Float32Array(Tq * hd),
  /** Optional capture of attention probabilities: row i written at probs[(rowOffset + i) * probStride + j]. */
  probs?: { data: Float32Array; stride: number; rowOffset: number },
): Float32Array {
  const sc = 1 / Math.sqrt(hd);
  const scores = new Float64Array(pos0 + Tq);
  for (let i = 0; i < Tq; i++) {
    const n = pos0 + i + 1;
    let m = -Infinity;
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let d = 0; d < hd; d++) s += q[i * hd + d] * k[j * hd + d];
      scores[j] = s * sc;
      m = Math.max(m, scores[j]);
    }
    let sum = 0;
    for (let j = 0; j < n; j++) {
      scores[j] = Math.exp(scores[j] - m);
      sum += scores[j];
    }
    if (probs) for (let j = 0; j < n; j++) probs.data[(probs.rowOffset + i) * probs.stride + j] = scores[j] / sum;
    for (let d = 0; d < hd; d++) {
      let acc = 0;
      for (let j = 0; j < n; j++) acc += scores[j] * v[j * hd + d];
      out[i * hd + d] = acc / sum;
    }
  }
  return out;
}

export function argmax(x: Float32Array): number {
  let best = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
  return best;
}

/** Indices of the k largest values, descending (ties -> lower index first). */
export function topK(x: Float32Array, k: number): Int32Array {
  const idx = Array.from({ length: x.length }, (_, i) => i).sort((a, b) => x[b] - x[a] || a - b);
  return Int32Array.from(idx.slice(0, k));
}
