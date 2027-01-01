# IRIS-GPT

**A GPU-native GPT-2–style Transformer inference engine for the browser, written from scratch in WebGPU + WGSL.**

No inference libraries: every operation of the forward pass — embedding, LayerNorm, the matrix multiplications, causal attention over a KV cache, GELU, the LM head and token selection — is a hand-written WGSL compute shader in [`shaders/`](shaders). A NumPy implementation is the correctness oracle; every kernel and the full model are checked against it.

![Inference Studio: generated tokens tinted by surprisal, with the GPU's top-k alternatives for the selected token](docs/img/playground.png)

## Also inside: Qwen3-0.6B in pure NumPy

[`python/qwen3/`](python/qwen3) is a second engine that runs **Qwen3-0.6B** (596M parameters) with NumPy only — RMSNorm, RoPE, grouped-query attention with QK-norm, SwiGLU, a KV cache and Qwen's byte-level BPE, written from scratch.

* Logits match Hugging Face `transformers` to **7.3 × 10⁻⁵** (100 % top-1 agreement); greedy generation is token-for-token identical.
* **16.2 tok/s** decoding on a 4-vCPU cloud CPU; the KV cache is **6.05×** faster than recomputing.
* `npm run qwen3:download && npm run qwen3:chat` — details in [docs/QWEN3.md](docs/QWEN3.md); results on the site's **Qwen3** tab.

## What you can see in the app

* **Inference Studio** — a base-model document editor. Every generated token is tinted by its surprisal (or the model's entropy); hover one to see the candidates the GPU top-k kernel returned, their probabilities, and that token's wall/GPU latency. Live per-token latency, surprisal and entropy charts, and a KV-cache occupancy map.
* **Interpret** — attention maps for all layers × heads (the most focused head is picked automatically), attention of any token over its context, and a logit lens over the residual stream.
* **Live telemetry strip** — device, decode tok/s, GPU ms/token, KV-cache fill, memory, weight format and kernel-tuning state, on every page.
* **Benchmark Lab**, **Hardware** (with the GPU self-test), **Performance** (per-kernel timestamp profile), **Architecture** (the engine's real dispatch list) and **Models**.

![Interpret: attention from a selected token, attention matrices for all heads, and a logit lens](docs/img/interpret.png)

## Highlights

* **Real GPU execution.** One command buffer per token; weights, activations and the KV cache stay on the GPU; only the sampled token id (4 bytes) or the top-k candidates come back.
* **Kernels:** naive, tiled (shared-memory + register-blocked) and split-K matrix–vector matmuls with fused bias/GELU/residual epilogues; fused and unfused causal attention; workgroup- and subgroup-reduction LayerNorm; GPU argmax, top-k and repetition penalty.
* **Numerics:** FP32 baseline; FP16 weight storage (portable packed-u32 path and native `shader-f16` path); experimental per-channel INT8 — each tested independently, all with FP32 accumulation.
* **KV cache** with prefill / incremental decode, prefix reuse across chat turns, and an equivalence test against full-sequence logits.
* **Measured, not assumed:** an autotuner times workgroup configurations on *your* GPU and caches the winner; timestamp-query profiling per kernel; a benchmark lab with JSON/CSV export.
* **Robustness:** runtime feature detection, memory budgets checked before allocation, device-loss recovery, and a CPU fallback that is always visibly labelled.
* **Models:** a 5.3M-parameter model trained from scratch here on Tiny Shakespeare (bundled), and an importer for **GPT-2 small (124M)** whose tokenizer and logits are validated against Hugging Face `transformers`.

## Quick start (Windows)

Requirements: [Node.js 22 LTS](https://nodejs.org), Git, Chrome 121+.

```powershell
git clone https://github.com/manuaishika/minigpt.git
cd minigpt
npm install
npm run dev
```

Open http://localhost:5173 in Chrome. The badge in the top-right shows what is actually running the model — `WEBGPU · intel …` on your GPU, or an amber `CPU FALLBACK` with the reason.

Then, on the **Hardware** tab, press **Run GPU self-test** to verify every kernel against the CPU reference on your own GPU, and use **Benchmark Lab** for measurements.

Production build: `npm run build` then `npm run preview` (http://localhost:4173).

### Optional: GPT-2 small

```powershell
pip install numpy regex
npm run import:gpt2        # downloads 548 MB from Hugging Face, writes public/models/gpt2 (249 MB, f16)
```

Then choose *GPT-2 small* in the Playground or Models tab (≈ 345 MiB of GPU memory).

## Results

See [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) for the full engineering report. In short:

* **Correctness:** 80/80 applicable GPU self-test checks pass (1 reported as unsupported: native f16 needs `shader-f16`). FP32 GPU kernels agree with the CPU reference to ~1e-6; full-model GPU logits agree with NumPy to ~2e-6 (tiny model) and ~4e-5 (GPT-2, logits up to 127).
* **Performance:** all numbers in this repository so far were measured on the **SwiftShader software WebGPU adapter** (a CPU emulation of a GPU in a cloud container), because the Intel Iris Xe target laptop was not available to the build environment. They are useful for relative comparisons only. Run `npm run bench -- --full` with `IRIS_GPU=hardware` on the laptop to produce real Iris Xe numbers (see [BENCHMARKING](docs/BENCHMARKING.md)).

## Testing

```bash
npm run test:all        # typecheck, Vitest, pytest, production build, Playwright
```

| suite | count | what |
|---|---|---|
| pytest (`python/tests`) | 26 | NumPy reference ops & model vs PyTorch, Qwen3 engine vs `transformers`, KV cache, tokenizers, model format validation |
| Vitest (`tests/unit`) | 47 | TS CPU reference vs NumPy fixtures, Python↔TS tokenizer parity, manifest validation, f16 conversion, sampling, interpretability probes |
| Playwright (`tests/browser`) | 22 | GPU self-test (81 checks), WebGPU init, generation, KV-cache reuse, cancellation, context limit, device loss, budgets, invalid models, missing features, autotuner, UI, CPU fallback, GPT-2 |

Browser tests run real WGSL through WebGPU. By default they use Chromium's SwiftShader adapter so they work in CI; set `IRIS_GPU=hardware` to run them on your GPU.

## Documentation

* [ARCHITECTURE](docs/ARCHITECTURE.md) — layers, correctness chain, generation loop, fallback and recovery
* [GPU_DESIGN](docs/GPU_DESIGN.md) — kernels, memory layouts, weight formats, autotuning, memory management
* [MODEL_FORMAT](docs/MODEL_FORMAT.md) — `model.json` / `weights.bin` / `tokenizer.json`, converters
* [BENCHMARKING](docs/BENCHMARKING.md) — suites, methodology, caveats
* [DEVELOPMENT](docs/DEVELOPMENT.md) — commands, layout, retraining, adding kernels
* [QWEN3](docs/QWEN3.md) — the NumPy Qwen3-0.6B engine, validation and benchmarks
* [ROADMAP](docs/ROADMAP.md) · [PROJECT_STATUS](PROJECT_STATUS.md) · [FINAL_REPORT](docs/FINAL_REPORT.md)

## Honest limitations

* The bundled model is 5.3M parameters trained for ~12 minutes on 1 MB of Shakespeare (best validation loss 5.04). It produces Shakespeare-flavoured text, not answers. It is not an assistant.
* No Intel Iris Xe measurements are in the repository yet (see above).
* INT8 is experimental: kernels are exact w.r.t. the dequantized weights, but output quality loss has not been evaluated with a perplexity benchmark.
* GPT-2 support is validated for logits on test prompts; it is labelled experimental in the UI.

## Acknowledgements

Architecturally inspired by [gpt2-webgpu](https://github.com/retrogtx/gpt2-webgpu) and [WebGPT](https://github.com/0hq/webgpt); no code was copied. Training data: Tiny Shakespeare (public-domain texts). GPT-2 weights: OpenAI (MIT), downloaded on demand.

License: MIT.
