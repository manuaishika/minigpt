/** Descriptive statistics for benchmark samples. */
export interface Stats {
  n: number;
  mean: number;
  median: number;
  p95: number | null; // only reported with >= 20 samples
  min: number;
  max: number;
  std: number;
  variance: number;
}

export function summarize(samples: number[]): Stats {
  const n = samples.length;
  if (!n) return { n: 0, mean: NaN, median: NaN, p95: null, min: NaN, max: NaN, std: NaN, variance: NaN };
  const s = [...samples].sort((a, b) => a - b);
  const mean = s.reduce((a, b) => a + b, 0) / n;
  const variance = n > 1 ? s.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1) : 0;
  const q = (p: number) => {
    const idx = (n - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    return s[lo] + (s[hi] - s[lo]) * (idx - lo);
  };
  return { n, mean, median: q(0.5), p95: n >= 20 ? q(0.95) : null, min: s[0], max: s[n - 1], std: Math.sqrt(variance), variance };
}
