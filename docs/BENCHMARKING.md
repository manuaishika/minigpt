# Benchmarking

## Running

* **In the app**: Benchmark Lab → choose suites → *Run benchmarks* → export JSON/CSV.
* **Headless**: `npm run bench` (quick, software adapter) or on your real GPU:

```bash
IRIS_GPU=hardware IRIS_BROWSER_CHANNEL=chrome npm run bench -- --full
```

On Windows PowerShell:

```powershell
$env:IRIS_GPU="hardware"; $env:IRIS_BROWSER_CHANNEL="chrome"; npm run bench -- --full
```

Results are written to `benchmarks/results/<vendor>-<arch>-<mode>-<timestamp>.{json,csv}`.

## Suites

| suite | what | variants |
|---|---|---|
| `matmul` | decode-shaped (1×K×N) and prefill-shaped (M×K×N) products on the model's real shapes | CPU reference; naive; matvec / matvecBᵀ workgroup shapes; 5 tiled configs; f32 / f16 / int8 weights (full mode) |
| `attention` | causal attention incl. KV append | CPU; fused; unfused (4 kernels) at decode (1 query, 256 keys) and prefill (128 queries) |
| `model` | end-to-end engine | CPU engine; GPU baseline (naive+unfused); GPU optimized f32; f16; int8; f16-native and subgroups when supported. Prefill 32/128/255 tokens; decode with KV cache at position 128; decode **without** KV cache (full recompute) |
| `kernel-profile` | per-category GPU time of one decode step | requires `timestamp-query` |

## Methodology

* Warm-up iterations are discarded (≥ 1 for model runs, 2–5 for kernels).
* Repeated measurements are summarised by median (headline), mean, std,
  variance, min/max and p95 (only when n ≥ 20).
* **GPU time** = timestamp-query interval around the compute pass(es). It is
  reported only when the device supports `timestamp-query`.
* **Wall time** = host `performance.now()` around submit → completion
  (`onSubmittedWorkDone`) for kernels, or around the whole `forward()` call
  (encode + submit + GPU + readback) for the model. It is always labelled as
  wall time and never presented as GPU execution time.
* For model runs the result also records `encodeMs` (CPU dispatch overhead)
  and `readbackMs` (time waiting for `mapAsync`) per call.
* CPU numbers are single-threaded TypeScript on the browser main thread.
* Tokens/s for decode = 1000 / median per-token wall time.
* KV-cache speedup = median no-cache recompute time / median cached decode time.

## Caveats

* Browsers may quantise timestamps (Chrome: 100 µs) unless started with
  `--enable-webgpu-developer-features` (the Playwright and bench launchers pass it).
* Integrated GPUs share power and memory with the CPU; close other heavy
  applications and plug in the laptop for stable numbers.
* CI / this repository's recorded results use **SwiftShader**, a CPU-emulated
  WebGPU adapter. They validate methodology and relative kernel behaviour on
  that adapter only; they say nothing about Intel Iris Xe performance.
