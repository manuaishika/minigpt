# PROJECT_STATUS

Persistent status for IRIS-GPT. Update after every work session.

_Last updated: 2027-01-01_

## Stage summary

| # | stage | status | evidence |
|---|---|---|---|
| 1 | Inspect & establish | ✅ done | Node 22, Python 3.13, PyTorch CPU, Chromium with WebGPU (SwiftShader) in the build container |
| 2 | Mathematical reference | ✅ done | `python/reference/numpy_gpt.py`; 16 pytest tests incl. PyTorch parity |
| 3 | WebGPU foundation | ✅ done | runtime, memory manager, pipeline cache, timestamp timer |
| 4 | GPU kernels | ✅ done | 13 WGSL kernels + variants; 80/80 applicable self-test checks pass |
| 5 | Transformer on GPU | ✅ done | `GpuEngine`; logits vs NumPy ≤ 2.2e-6 (micro, tiny) |
| 6 | Generation & KV cache | ✅ done | prefill/decode, prefix reuse, sampling, cancellation; KV equivalence tests pass |
| 7 | Model pipeline | ✅ done | BPE + training (5.3M model, val loss 5.035) + converter; GPT-2 importer validated vs `transformers` |
| 8 | Performance engineering | ✅ done (on SwiftShader) | autotuner, profiling, f16/int8, benchmark suite; Iris Xe numbers pending |
| 9 | User interface | ✅ done | 7 pages incl. Inference Studio (token probabilities) and Interpret (attention, logit lens); UI Playwright tests |
| 10 | Release preparation | ✅ done | docs, CI, README, final report |
| 11 | Qwen3-0.6B NumPy engine | ✅ done | `python/qwen3/`; logits vs transformers 7.3e-5, greedy identical, 16.2 tok/s, KV cache 6.05×; Qwen3 tab on the site |

## Current test results (build container, SwiftShader WebGPU adapter)

* pytest: 26 passed (incl. 10 Qwen3 tests)
* Vitest: 47 passed
* Playwright: 22 tests — 21 passed, 1 skipped in the 2027-01-01 run (the GPT-2 test needs `npm run import:gpt2`; it passed when GPT-2 was imported); incl. autotune, GPT-2 on GPU, Studio inspector, Interpret UI and phone layout); GPU self-test 80 pass / 0 fail / 1 unsupported (`shader-f16`)
* `npm run build`: succeeds

## Blockers / not verified

1. **No Intel Iris Xe access from the build environment.** Everything GPU-related was executed on Chromium's SwiftShader adapter (real WGSL execution, emulated on CPU). Iris Xe correctness and performance must be verified on the laptop.
2. `shader-f16` path (`f16native`) compiled and wired but **not executed** (SwiftShader lacks the feature). The Iris Xe supports it, so the self-test will exercise it there.
3. (resolved) All commits are on `origin/main`, authored and committed solely by `manuaishika`.

## Exact next actions

1. On the laptop (PowerShell, repo root):
   ```powershell
   npm install
   npx playwright install chromium
   $env:IRIS_GPU="hardware"; $env:IRIS_BROWSER_CHANNEL="chrome"; npm run test:browser
   $env:IRIS_GPU="hardware"; $env:IRIS_BROWSER_CHANNEL="chrome"; npm run bench -- --full
   ```
2. Commit `benchmarks/results/*intel*` and update `docs/FINAL_REPORT.md` §6 with Iris Xe numbers.
3. Roadmap items in `docs/ROADMAP.md` (vectorised f16 matvec loads, flash-style prefill attention, worker-based CPU fallback).
