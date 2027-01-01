# IRIS-GPT — Final engineering report

_Date: 2026-11-30. Build environment: Linux cloud container (4 vCPU, 16 GB RAM), Node 22, Python 3.13, PyTorch 2.15 (CPU), Chromium 158 headless._

> **Read this first.** The target laptop (HP Pavilion Plus 14, Intel Core i5-1335U, Intel Iris Xe) was **not reachable** from the build environment. All GPU work was executed for real — WGSL compute shaders through the WebGPU API — but on Chromium's **SwiftShader** adapter, which implements WebGPU/Vulkan in software on the CPU. Correctness results transfer to any conforming GPU and must still be re-run on the Iris Xe (one command, §9). **Performance results below say nothing about Iris Xe performance**; they are reported because they were measured, not as a proxy for the laptop.

## 1. What was implemented

| area | implementation |
|---|---|
| Reference | NumPy GPT-2 forward pass with KV cache (`python/reference`), validated against PyTorch and Hugging Face `transformers` |
| Tokenizer | Byte-level BPE trainer/encoder in Python, encoder/decoder in TypeScript, identical ids; GPT-2 vocabulary importer |
| Training | PyTorch CPU pipeline: data prep with checksum, AdamW, cosine LR with warm-up, grad clipping, validation, seeded, smoke/default/long configs |
| Model format | `model.json` + 256-byte-aligned `weights.bin` (f32/f16) + `tokenizer.json`; strict validation in Python and TS |
| Converters | training checkpoint → engine (with PyTorch-vs-NumPy validation); GPT-2 safetensors → engine (with `transformers` validation) |
| WebGPU runtime | feature/limit detection, optional-feature negotiation, error scopes, uncaptured-error log, device-loss detection |
| Memory manager | per-category tracking, budget enforced before allocation, OOM error scopes, release-all on unload |
| Kernels (WGSL) | embedding, LayerNorm (workgroup + subgroup), naive / tiled register-blocked / split-K matvec / matvecᵀ matmuls with fused bias-GELU-residual, KV append, fused attention, unfused attention (scores, causal mask, softmax, AV), elementwise add/mul/scale/bias/GELU, repetition penalty, argmax, top-k |
| Numerics | f32; f16 storage via packed u32 (portable) and native `array<f16>` (`shader-f16`); per-channel int8; all with f32 accumulation |
| GPU engine | prebuilt dispatch plans for decode/prefill, single command buffer per token, minimal readback (argmax 4 B / top-k 8k B / logits) |
| KV cache | per-layer `[H, ctx, hd]` K and V, prefill + incremental decode, context validation, reset, prefix reuse across prompts, memory estimate |
| Generation | greedy, temperature, top-k, top-p, repetition penalty, seed, stop tokens/strings, max length, cancellation, streaming UTF-8 decode, timing stats |
| CPU fallback | full TypeScript engine; selected automatically only when WebGPU fails, always labelled |
| Profiling | timestamp queries (whole pass, or per dispatch), wall/encode/readback split |
| Autotuner | measures matvec / LM-head / tiled configurations **and the naive kernel** on the device; caches per adapter |
| Benchmarks | matmul, attention, end-to-end model, kernel profile; warm-up, median/mean/p95/std; JSON + CSV |
| UI | Playground, Hardware (+ GPU self-test), Performance (+ per-kernel profile), Benchmark Lab, Architecture Explorer (real dispatch plan), Model Manager |
| Tooling | Vitest, Playwright, pytest, GitHub Actions CI, docs |

## 2. What was tested

| suite | tests | result |
|---|---|---|
| pytest | 26 | **26 passed** |
| Vitest | 47 | **47 passed** |
| Playwright | 22 | **22 passed** |
| — of which GPU self-test checks | 81 | **80 passed, 0 failed, 1 unsupported** (native f16: adapter lacks `shader-f16`) |
| TypeScript typecheck | — | clean |
| Production build | — | succeeds |

Playwright covers: WebGPU initialisation and capability report; every kernel vs CPU; all autotune candidates; f16/int8 vs CPU on identically rounded weights; full-model logits vs NumPy (4 engine configurations); KV-cache decode == full-sequence logits; GPU greedy text == CPU greedy text; seeded sampling reproducibility; KV prefix reuse == cold start; cancellation; context-limit stop with prompt truncation; device loss → automatic recovery onto a new device; memory budget refusal; missing-model rejection; operation with optional features disabled (no GPU time claimed); autotuner + cache; UI generation on WebGPU; stop button; forced WebGPU removal → visible CPU fallback; hardware page; model manager; GPT-2 on GPU.

## 3. Numerical correctness (GPU vs references)

Max absolute error, tolerances `|gpu − ref| ≤ atol + rtol·|ref|`:

| check | max error | tolerance |
|---|---|---|
| matmul naive/tiled/Bᵀ, odd shapes, fused bias+GELU+residual | 1.4e-6 – 7.6e-6 | 2e-4 + 1e-4·\|ref\| |
| matvec / matvecBᵀ (all autotune candidates) | ≤ 3.2e-6 | same |
| f16 weights vs CPU on f16-rounded weights | 9.5e-7 | same (vs unrounded f32 weights: 1.2e-3) |
| int8 weights vs CPU on dequantized weights | 7.2e-7 | same (quantization error vs f32: 3.2e-2) |
| LayerNorm (workgroup, subgroup, last-row) | 9.5e-7 | 1e-4 + 1e-4·\|ref\| |
| softmax (incl. 1e4 logit) | 1.2e-7 | 1e-6 + 1e-4·\|ref\| |
| attention fused / unfused, rows ∈ {1,5,9,64}, pos0 ∈ {0,12,37} | ≤ 7.8e-7 | 1e-4 + 1e-4·\|ref\| |
| top-k (k=40) with penalty: ids identical, values | 0 | 1e-6 |
| micro model (odd dims) full logits vs NumPy, 4 configs | ≤ 2.2e-6 | 2e-4 |
| micro model KV-cache decode vs full-sequence | ≤ 2.2e-6 | 2e-4 |
| micro model f16 / int8 engine vs CPU engine on same weights | 2.0e-6 / 2.0e-6 | 2e-4 (drift vs f32: 2.9e-3 / 7.9e-2; argmax 11/11 both) |
| tiny-shakespeare last-token logits vs NumPy | 1.9e-6 | 2e-4 (argmax identical) |
| GPT-2 small (f16 file) last-token logits vs NumPy | 3.8e-5 (max \|logit\| 127) | 1e-2 (argmax identical) |

Reference chain: NumPy (float64) ↔ PyTorch (micro model: < 1e-4), NumPy ↔ `transformers` GPT-2 (f32 file: 9.2e-5; tokenizer ids identical).

## 4. GPU execution evidence

* `navigator.gpu.requestAdapter()` → vendor `google`, architecture `swiftshader`, `isFallbackAdapter: true`; features `subgroups`, `timestamp-query` (no `shader-f16`).
* Every forward pass on the WebGPU backend is timed with timestamp queries; for a tiny-model decode step the GPU interval (205.7 ms) accounts for 98.7 % of the call's wall time (208.4 ms).
* The per-kernel profile attributes time to the individual WGSL dispatches (table §6).
* Destroying the `GPUDevice` makes the engine fail with `DeviceLostError` and triggers recovery — the computation demonstrably depends on the device.
* When `navigator.gpu` is removed, the app reports `CPU FALLBACK` with the reason; GPU statistics show "—".

## 5. Hardware information (as measured)

| | build environment | target (not measured) |
|---|---|---|
| CPU | 4 vCPU (cloud) | Intel Core i5-1335U |
| GPU / WebGPU adapter | SwiftShader (software, Vulkan emulated on CPU) | Intel Iris Xe (Gen12) via D3D12 |
| subgroup size | 4 | (8–32 expected; measured at runtime) |
| maxBufferSize / maxStorageBufferBindingSize | 1 GiB / 1 GiB | measured at runtime |
| maxComputeWorkgroupStorageSize | 32 KiB | measured at runtime |

## 6. Measured performance (SwiftShader software adapter — NOT Iris Xe)

Tiny model (5.32M parameters), Chromium headless, medians. Source: `benchmarks/results/google-swiftshader-*` ¹.

### End-to-end

| engine | prefill 128 tok | decode/token (pos 128, KV cache) | tok/s | decode without KV cache | KV speedup | GPU memory |
|---|---|---|---|---|---|---|
| CPU reference (TypeScript) | 929 ms | 10.8 ms | 93.0 | 897 ms | 83.5× | 22.3 MiB (host) |
| GPU baseline f32 (naive, unfused) | 2072 ms | 34.3 ms | 29.2 | 1978 ms | 57.8× | 28.2 MiB |
| GPU optimized f32, default configs | 2335 ms | 208.4 ms | 4.8 | 3426 ms | 16.4× | 25.2 MiB |
| GPU optimized f16, default configs | 3192 ms | 240.0 ms | 4.2 | 4094 ms | 17.1× | 15.2 MiB |
| GPU optimized int8, default configs | 2527 ms | 216.7 ms | 4.6 | 3094 ms | 14.3× | 10.2 MiB |
| GPU optimized f32 + subgroups | 2220 ms | 192.6 ms | 5.2 | 3115 ms | 16.2× | 25.2 MiB |
| GPU autotuned f32 (selected: naive kernels for decode, LM head and prefill; fused attention + epilogues) ² | 1921 ms | 33.2 ms | 30.2 | 1765 ms | 53.2× | 25.2 MiB |

¹ All rows except the autotuned one come from the full run; the autotuned row from a second model-only run (`*-full-model-*`). Run-to-run variance on the shared cloud CPU is significant: the baseline's decode median was 34.3 ms in the first run and 54.6 ms in the second; compare rows within one file.
² The autotuner measured all candidates on this adapter and chose the naive kernel family for every role — 6.3× faster decode than the untuned "optimized" defaults.

### Decode-step GPU profile (optimized f32, default configs; timestamp per dispatch)

| category | ms |
|---|---|
| LM head (matvecBᵀ 32×8, 8192×256) | 152.6 |
| matvec projections (16 dispatches) | 41.6 |
| LayerNorm (9) | 8.2 |
| attention (4, fused) | 3.4 |
| sampling (argmax) | 1.1 |
| KV append + embedding | 0.3 |

### Kernel micro-benchmarks (GPU time, medians)

| problem | CPU | naive | best matvec / tiled config |
|---|---|---|---|
| decode QKV 1×256×768 | 0.55 ms | 1.01 ms | matvec 256×1: 1.84 ms |
| decode LM head 1×256×8192 (Bᵀ) | 3.70 ms | 9.18 ms | matvecBᵀ 8×32: 38.4 ms |
| prefill 128×256×1024 | 93.8 ms | 104.8 ms | tiled 16×8 r4×4 bk8 (f16): 126.2 ms |
| 256×768×768 | 268.6 ms | 516.6 ms | tiled 8×8 r4×4: 611.2 ms |
| attention decode, 256 keys | 0.05 ms | — | fused 1.43 ms / unfused 1.36 ms |
| attention prefill, 128 queries | 12.1 ms | — | fused 49.2 ms / unfused 58.4 ms |

### Interpretation

* **KV caching** is the one optimisation that wins everywhere: 14–83× faster per decoded token than recomputing the prefix.
* **On SwiftShader, the "optimized" kernels lose to the naive ones.** SwiftShader runs each workgroup on CPU threads and implements `workgroupBarrier()` by switching between fibres, so kernels built around shared memory and tree reductions (tiled, split-K matvec, 32-lane LM head) pay a cost real GPUs don't. Within the reduction-based family the ranking still follows expectations (register blocking 4×4 is 4.2× faster than 1×1; the thread-per-output LM head is 12× faster than the 64-lane one).
* **The CPU reference beats SwiftShader** because SwiftShader is itself a CPU emulation with extra overhead. This is not evidence about real-GPU behaviour.
* f16/int8 reduce memory 1.7×/2.5× as designed, but bring no speed on an emulated adapter where unpacking costs ALU time and there is no real memory-bandwidth bottleneck.
* Consequence for the design: kernel families and workgroup shapes are **chosen by the autotuner on the device**, including the naive kernel as a candidate, rather than assumed. On the Iris Xe the expected outcome is matvec/tiled + f16 winning, but this must be measured.

## 7. Memory usage

| model | format | weights | KV cache | activations + scratch | total GPU |
|---|---|---|---|---|---|
| tiny (5.3M) | f32 | 20.3 MiB | 2.0 MiB | 2.9 MiB | 25.2 MiB |
| tiny | f16 | 10.3 MiB | 2.0 MiB | 2.9 MiB | 15.2 MiB |
| tiny | int8 | 5.3 MiB | 2.0 MiB | 2.9 MiB | 10.2 MiB |
| GPT-2 small (124M) | f16 | ~239 MiB | 72 MiB | ~34 MiB | 344.7 MiB |

Default budget 1 GiB (configurable); estimates are checked before allocating.

## 8. Optimisations implemented

1. KV cache with prefix reuse (largest measured win).
2. Single command buffer and single compute pass per token; pipelines and bind groups built once; no allocations during generation.
3. Minimal readback: GPU argmax (4 B) / GPU top-k with on-GPU repetition penalty (8k B) instead of 32 KB of logits.
4. Fused matmul epilogues (bias, GELU, residual) — 3 fewer dispatches + round trips per linear layer.
5. Fused attention with scores in workgroup memory, implicit causal mask, vec4 key loads.
6. Tiled register-blocked matmul for prefill; split-K matvec and Bᵀ matvec for decode.
7. f16 and int8 weight storage (2× / 4× fewer weight bytes) with f32 accumulation.
8. Subgroup reductions in LayerNorm (layout-independent).
9. On-device autotuning of kernel family and workgroup shapes, cached per adapter.

## 9. Remaining limitations / not verified

* **Iris Xe not measured.** Run on the laptop:
  ```powershell
  npm install; npx playwright install chromium
  $env:IRIS_GPU="hardware"; $env:IRIS_BROWSER_CHANNEL="chrome"; npm run test:browser
  $env:IRIS_GPU="hardware"; $env:IRIS_BROWSER_CHANNEL="chrome"; npm run bench -- --full
  ```
  or open the app and use Hardware → *Run GPU self-test* and Benchmark Lab → *Export*.
* Native f16 (`f16native`) path never executed here (no `shader-f16`).
* Model quality: 5.3M-parameter model, val loss 5.04 (perplexity ≈ 154) on Tiny Shakespeare; overfits after ~1200 steps; not an assistant.
* INT8 output quality not evaluated with perplexity; GPT-2 validated on logits for test prompts only.
* CPU fallback runs on the main thread (yields between tokens; long prefills block the UI briefly).
* Parameter target: the spec's initial configuration yields 5.3M parameters (not 10–15M); the `small` preset (13.9M) exists but was not trained.
* Chrome may quantise timestamps unless `--enable-webgpu-developer-features` is used (the bench/test launchers pass it).

## 10. Commands (Windows)

```powershell
git clone https://github.com/manuaishika/minigpt.git
cd minigpt
npm install
npm run dev                 # http://localhost:5173
npm run build; npm run preview   # production build at http://localhost:4173
npm run test:all            # needs Python with numpy, regex, pytest, torch (CPU)
```

## 11. Addendum (2027-01-01): Qwen3-0.6B NumPy engine

A second engine, `python/qwen3/`, runs Qwen/Qwen3-0.6B (596,049,920 parameters) in pure NumPy
(float32). Validation against `transformers` Qwen3ForCausalLM (float32, same checkpoint):
max |logit difference| 7.34e-5 over 4 prompts (max |logit| 24.3), 100 % top-1 agreement,
KV-cached decoding within 7.3e-5 of full recompute, greedy chat generation token-identical.
Decoding on the 4-vCPU build container: 61.8 ms/token (16.2 tok/s) with the KV cache,
373.7 ms/token without (6.05× speed-up); `transformers` float32 on the same CPU: 8.2 tok/s
end-to-end. Details and limits: [QWEN3.md](QWEN3.md).
