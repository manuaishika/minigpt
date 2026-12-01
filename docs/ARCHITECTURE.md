# Architecture

IRIS-GPT is split into layers with one-directional dependencies:

```
 UI (React)            src/app/            pages, components, hooks (no math)
   │
 Orchestration         src/core/           engine interface, EngineManager, generation loop,
   │                                       sampling, tokenizer, model format, config
   ├── GPU backend     src/gpu/            runtime, memory manager, pipeline cache,
   │                                       kernel dispatch, GpuEngine, profiler, autotuner, self-test
   │      └── shaders/                     WGSL kernels (composed at runtime)
   └── CPU backend     src/cpu/reference/  TypeScript reference ops + CpuEngine
 Benchmarks            src/benchmark/      suite, statistics, CSV export
 Python                python/             NumPy oracle, tokenizer training, PyTorch training,
                                           checkpoint converters, fixture generation
```

## Correctness chain

```
 NumPy reference (python/reference/numpy_gpt.py, float64)
   ├── validated against PyTorch (training model) and Hugging Face transformers (GPT-2)
   ├── generates fixtures  ──►  TypeScript CPU reference (Vitest, tests/unit)
   └── generates fixtures  ──►  WebGPU kernels + full GPU model (Playwright, tests/browser,
                                and the in-app self-test on the user's own GPU)
```

The GPU is never its own reference. Every kernel is compared with the CPU
reference ops, which are themselves compared with NumPy. Full-model GPU logits
are compared directly against NumPy logits.

## Model

GPT-2 style decoder-only Transformer, pre-LayerNorm:

```
x = wte[tokens] + wpe[pos0 : pos0+T]
for each layer:
    h   = LN1(x)
    q,k,v = split(h @ W_qkv + b_qkv)                       # [T, 3D]
    a   = softmax(q kᵀ / √hd + causal_mask) v              # per head, over the KV cache
    x   = x + a @ W_o + b_o
    x   = x + GELU_tanh(LN2(x) @ W_fc + b_fc) @ W_proj + b_proj
logits = LN_f(x) @ wteᵀ                                    # tied LM head
```

Configurations (`src/core/config/modelConfig.ts`, `python/reference/config.py`):

| preset | vocab | d | layers | heads | ctx | ff | parameters |
|---|---|---|---|---|---|---|---|
| tiny  | 8192  | 256 | 4  | 4  | 256  | 1024 | 5,322,240 |
| small | 8192  | 384 | 6  | 6  | 256  | 1536 | 13,891,584 |
| gpt2  | 50257 | 768 | 12 | 12 | 1024 | 3072 | 124,439,808 |

Parameter counts are computed programmatically and asserted in both test suites.
The spec's initial configuration (d=256, 4 layers, ff=1024) has 5.3M parameters,
not 10–15M; the `small` preset is the one in the 10–15M band.

## Engine interface

Both backends implement `InferenceEngine` (`src/core/engine.ts`):

* `forward(tokens, readback)` appends `tokens` at the current KV position and
  runs the model (prefill if many tokens, decode if one).
* `readback` selects what comes back to the CPU: one argmax id, top-k
  candidates, or the full last-position logits.
* `reset()` clears the KV cache; `memory()` reports allocations.

## Generation loop (`src/core/generation/generator.ts`)

1. Tokenise; an empty prompt starts from `<|endoftext|>` (GPT-2 convention).
2. If the engine's cached tokens are a strict prefix of the new prompt, only
   the suffix is prefilled (multi-turn chat reuse). Otherwise reset.
3. Choose readback: temperature 0 → GPU argmax; 1 ≤ top-k ≤ 64 → GPU top-k;
   otherwise full logits.
4. Sampling order: repetition penalty → (greedy) → temperature → top-k →
   softmax → top-p → seeded PRNG (mulberry32). Identical code path on CPU and GPU.
5. Stop on EOS / stop tokens / stop strings / cancellation (AbortSignal) /
   max tokens / context limit. The prompt is left-truncated to leave room for
   `maxNewTokens` and the truncation is reported in the stats.

## Backend selection and failure handling (`src/core/engineManager.ts`)

* WebGPU is tried first. If it is unavailable or engine creation fails, the
  CPU engine is used and `fallbackReason` is set. The UI then shows an amber
  **CPU FALLBACK** badge and a banner with the reason on every page.
* On `device.lost`, the manager creates a new device, re-uploads the weights
  (kept in host memory) and rebuilds the plan. If recovery fails, it falls
  back to CPU — again visibly.
* Optional autotuning measures kernel workgroup shapes on the actual GPU
  before building the engine (see GPU_DESIGN.md).

## UI

Boot never blocks on tuning: the engine starts with cached (or default)
kernel configurations, shows a live boot log with download progress, and the
autotuner runs in the background, hot-swapping the engine between
generations when it finishes.

Seven pages: Studio (streaming generation with per-token probability heat, a
token inspector fed by the GPU top-k readback, live latency/entropy charts),
Interpret (attention maps for every layer/head and a logit lens, computed by
the CPU reference engine via `src/cpu/reference/interp.ts`),
Hardware (adapter info, features, limits, runtime log, GPU self-test),
Performance (live stats, memory breakdown, per-kernel GPU profile), Benchmark
Lab (suites + JSON/CSV export), Architecture (data-flow diagram, KV cache
explanation, the engine's real dispatch list) and Models (load/unload/files,
metadata, memory estimate, engine options).

The page never reports GPU statistics it did not measure: GPU time is shown
only when timestamp queries are available; otherwise "—".
